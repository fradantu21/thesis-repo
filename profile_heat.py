"""Resumable heat profiling: one Slurm job per capture."""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'results/slurm/profiling'
QUEUE_PREFIX = 'heat-profile:' + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12] + ':'
TOOLS = {
    'cuda': ('cuda-sm80', 'cuda__nvcc-13.3.73'),
    'gcc16': ('openmp-gcc16-sm80', 'openmp__gcc-16.2.0'),
    'clang22': ('openmp-clang22-sm80', 'openmp__clang-22.1.8'),
    'nvhpc': ('openmp-nvhpc-sm80', 'openmp__nvhpc-26.5.0'),
}


def positive(value):
    if not re.fullmatch(r'[1-9][0-9]*', str(value)):
        raise argparse.ArgumentTypeError('expected a positive integer')
    return int(value)


def settings():
    return {key: positive(os.environ.get(env, default)) for key, env, default in [
        ('size', 'PROFILE_SIZE', '2048'), ('steps', 'PROFILE_STEPS', '1000'),
        ('blocks', 'PROFILE_BLOCKS', '128'), ('threads', 'PROFILE_THREADS', '256'),
        ('gcc_threads', 'PROFILE_GCC_SYNC_THREADS', '8'), ('host_threads', 'PROFILE_HOST_THREADS', '4')]}


@dataclass(frozen=True)
class Case:
    study: str
    profiler: str
    variant: str
    toolchain: str
    size: int
    steps: int
    blocks: int
    threads: int
    host_threads: int = 0

    def __post_init__(self):
        if (self.study not in ('heat', 'allocations') or self.profiler not in ('ncu', 'nsys')
                or self.variant not in ('sync', 'async', 'task') or self.toolchain not in TOOLS):
            raise ValueError('invalid profiling case')
        for value in (self.size, self.steps, self.blocks, self.threads):
            positive(value)
        if self.variant == 'task' and self.toolchain != 'cuda':
            positive(self.host_threads)
        if self.study == 'allocations' and (
                self.profiler != 'nsys' or self.variant != 'sync' or self.toolchain != 'gcc16'):
            raise ValueError('invalid GCC allocation case')

    @property
    def kernel(self):
        if self.variant == 'sync':
            return 'heat_diffusion_gcc' if self.toolchain == 'gcc16' else 'heat_diffusion_float'
        return 'heat_diffusion_' + self.variant

    @property
    def executable(self):
        preset, tag = TOOLS[self.toolchain]
        return ROOT / 'build' / preset / 'bin' / f'{self.kernel}__{tag}__sm80'

    @property
    def arguments(self):
        args = ['--size', str(self.size), '--steps', str(self.steps), '--blocks', str(self.blocks),
                '--threads', str(self.threads), '--samples', '1', '--warmups', '0']
        return args + (['--host_threads', str(self.host_threads)] if self.host_threads else [])

    @property
    def report(self):
        tag = TOOLS[self.toolchain][1]
        controls = f'n{self.size}_s{self.steps}_b{self.blocks}_t{self.threads}'
        if self.study == 'allocations':
            directory = ROOT / 'results/nsight/heat_gcc_allocations' / f'n{self.size}_b{self.blocks}_t{self.threads}'
            name = f'heat_sync_simd__{tag}__{controls}'
        else:
            directory = ROOT / 'results/nsight/heat_toolchains' / self.variant / self.profiler
            name = f'{self.kernel}__{tag}__{controls}' + (f'_h{self.host_threads}' if self.host_threads else '')
        return directory / name

    @property
    def files(self):
        extensions = ('.ncu-rep',) if self.profiler == 'ncu' else ('.nsys-rep', '.sqlite')
        return [Path(str(self.report) + extension) for extension in extensions]

    @property
    def marker(self):
        return Path(str(self.report) + '.done.json')

    @property
    def key(self):
        return hashlib.sha256(str(self.report).encode()).hexdigest()[:20]

    @property
    def job_name(self):
        host = f'_h{self.host_threads}' if self.host_threads else ''
        return (f'prof_{self.profiler}_{self.variant}_{self.toolchain}_n{self.size}_s{self.steps}{host}'
                if self.study == 'heat' else f'prof_alloc_gcc16_s{self.steps}')


def cases_for(selection, config):
    cases = []
    if selection in ('all', 'nsys'):
        # Matched Clang comparison, including small grids and two host workers.
        for size in (256, 2048):
            for variant in ('sync', 'async', 'task'):
                cases.append(Case('heat', 'nsys', variant, 'clang22', size,
                                  1000, 128, 256, 2 if variant == 'task' else 0))
    if selection != 'allocations':
        profilers = ('ncu', 'nsys') if selection == 'all' else (selection,)
        for variant in ('sync', 'async', 'task'):
            for toolchain in TOOLS:
                for profiler in profilers:
                    threads = config['gcc_threads'] if variant == 'sync' and toolchain == 'gcc16' else config['threads']
                    host = config['host_threads'] if variant == 'task' and toolchain != 'cuda' else 0
                    cases.append(Case('heat', profiler, variant, toolchain, config['size'],
                                      config['steps'], config['blocks'], threads, host))
    if selection in ('all', 'allocations'):
        cases += [Case('allocations', 'nsys', 'sync', 'gcc16', config['size'], steps,
                       config['blocks'], config['gcc_threads']) for steps in (500, 1000, 1500)]
    return list(dict.fromkeys(cases))


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.checkpoint-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def complete(case):
    try:
        checkpoint = json.loads(case.marker.read_text())
        return (checkpoint['version'] == 1 and checkpoint['exit_code'] == 0
                and checkpoint['case'] == asdict(case)
                and checkpoint['executable_sha256'] == digest(case.executable)
                and all(path.is_file() and path.stat().st_size > 0
                        and checkpoint['files'][path.name] == digest(path) for path in case.files))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def allocation_row(case):
    with sqlite3.connect(case.files[1].as_uri() + '?mode=ro', uri=True) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        api = []
        # NSYS can put Driver API calls in the unified RUNTIME table
        # (eventClass=CUDA_DRIVER), or in a separate DRIVER table.
        # Select one source containing the cuMem* calls to avoid double counting.
        for table in ('CUPTI_ACTIVITY_KIND_DRIVER', 'CUPTI_ACTIVITY_KIND_RUNTIME'):
            if table not in tables:
                continue
            rows = connection.execute(f'''
                SELECT s.value, COUNT(*), SUM(a.end - a.start)
                FROM {table} AS a
                JOIN StringIds AS s ON a.nameId = s.id
                WHERE s.value LIKE 'cuMemAlloc%' OR s.value LIKE 'cuMemFree%'
                GROUP BY s.value
            ''').fetchall()
            if any(re.fullmatch(r'cuMemAlloc(?:_v\d+)?', name) for name, _, _ in rows):
                api = rows
                break
    alloc = [(count, ns) for name, count, ns in api if re.fullmatch(r'cuMemAlloc(?:_v\d+)?', name)]
    free = [(count, ns) for name, count, ns in api if re.fullmatch(r'cuMemFree(?:_v\d+)?', name)]
    if not alloc or not free:
        raise ValueError(f'cuMemAlloc/cuMemFree calls not found in {case.files[1]}')
    count_a, count_f = sum(count for count, _ in alloc), sum(count for count, _ in free)
    ms_a, ms_f = sum(ns for _, ns in alloc) / 1e6, sum(ns for _, ns in free) / 1e6
    return dict(steps=case.steps, alloc_calls=count_a, free_calls=count_f,
                alloc_total_ms=ms_a, free_total_ms=ms_f, alloc_free_total_ms=ms_a + ms_f,
                alloc_calls_minus_2steps=count_a - 2 * case.steps, free_calls_minus_2steps=count_f - 2 * case.steps)


def summarize_allocations(case, existing=False):
    with locked(case.report.parent / '.summary.lock'):
        rows = []
        for steps in (500, 1000, 1500):
            candidate = replace(case, steps=steps)
            available = (all(path.is_file() and path.stat().st_size > 0 for path in candidate.files)
                         if existing else complete(candidate))
            if available:
                rows.append(allocation_row(candidate))
        fields = ['steps', 'alloc_calls', 'free_calls', 'alloc_total_ms', 'free_total_ms',
                  'alloc_free_total_ms', 'alloc_calls_minus_2steps', 'free_calls_minus_2steps']
        summary = case.report.parent / 'allocation_summary.csv'
        fd, temporary = tempfile.mkstemp(prefix='.summary-', dir=summary.parent)
        try:
            with os.fdopen(fd, 'w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temporary, summary)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        print(f'\nAllocation summary: {len(rows)}/3 {"available" if existing else "completed"} cases', flush=True)
        print(f'{"Steps":>6} {"Alloc calls":>12} {"Free calls":>12} {"Alloc ms":>12} {"Free ms":>12}', flush=True)
        for row in rows:
            print(f'{row["steps"]:6d} {row["alloc_calls"]:12d} {row["free_calls"]:12d} '
                  f'{row["alloc_total_ms"]:12.3f} {row["free_total_ms"]:12.3f}', flush=True)
        for left, right in zip(rows, rows[1:]):
            delta = right['steps'] - left['steps']
            print(f'{left["steps"]} -> {right["steps"]}: '
                  f'additional alloc/step={(right["alloc_calls"] - left["alloc_calls"]) / delta:.3f}, '
                  f'free/step={(right["free_calls"] - left["free_calls"]) / delta:.3f}, '
                  f'additional alloc+free ms/step={(right["alloc_free_total_ms"] - left["alloc_free_total_ms"]) / delta:.6f}', flush=True)
        if len(rows) == 3:
            offsets_a = {row['alloc_calls_minus_2steps'] for row in rows}
            offsets_f = {row['free_calls_minus_2steps'] for row in rows}
            if len(offsets_a) == len(offsets_f) == 1:
                print(f'Counts fit 2*steps plus fixed offsets: alloc={offsets_a.pop()}, free={offsets_f.pop()}.', flush=True)
            else:
                print('Counts do not fit 2*steps plus constant overhead.', flush=True)
                offsets_a = {row['alloc_calls'] - row['steps'] for row in rows}
                offsets_f = {row['free_calls'] - row['steps'] for row in rows}
                if len(offsets_a) == len(offsets_f) == 1:
                    print(f'Counts fit steps plus fixed offsets: alloc={offsets_a.pop()}, free={offsets_f.pop()}.', flush=True)
        if existing:
            print('Recovered from existing reports; no profiler was run and no completion markers were created.', flush=True)
        print(f'CSV: {summary}\nWhole-process host API durations; do not add them to GPU time.', flush=True)


def checked_run(command):
    result = subprocess.run([str(arg) for arg in command], cwd=ROOT)
    if result.returncode:
        raise RuntimeError(f'{command[0]} exited with status {result.returncode}')


def profiler_command(profiler):
    default = '/usr/local/cuda/bin/ncu' if profiler == 'ncu' else 'nsys'
    requested = os.environ.get(profiler.upper() + '_BIN', default)
    resolved = shutil.which(requested)
    if not resolved:
        raise RuntimeError(f'{profiler} executable not available: {requested}; set {profiler.upper()}_BIN to its absolute path')
    return resolved


def run_case(case, force=False):
    with locked(Path(str(case.report) + '.lock')):
        if not force and complete(case):
            print(f'SKIP completed: {case.job_name}', flush=True)
            if case.study == 'allocations':
                summarize_allocations(case)
            return
        if not os.access(case.executable, os.X_OK):
            raise RuntimeError(f'executable missing or not executable: {case.executable}')
        profiler = profiler_command(case.profiler)
        if case.host_threads and int(os.environ.get('SLURM_CPUS_PER_TASK', case.host_threads)) < case.host_threads:
            raise RuntimeError(f'request at least {case.host_threads} CPUs per task')
        case.marker.unlink(missing_ok=True)
        binary_hash = digest(case.executable)
        staging = Path(tempfile.mkdtemp(prefix='.capture-', dir=case.report.parent))
        prefix = staging / 'report'
        expected = [staging / ('report' + path.suffix) for path in case.files]
        os.environ['OMP_TARGET_OFFLOAD'] = 'MANDATORY'
        print(f'\n{case.job_name}: N={case.size}, steps={case.steps}, blocks/teams={case.blocks}, '
              f'threads={case.threads}, host workers={case.host_threads}\nReport: {case.report}', flush=True)
        try:
            app = [str(case.executable), *case.arguments]
            if case.profiler == 'ncu':
                regex = 'heat_step' if case.toolchain == 'cuda' else 'launch_heat_step' if case.variant == 'task' else 'evolve'
                checked_run([profiler, '--target-processes', 'all', '--set', 'full', '--kernel-name-base', 'demangled',
                             '--kernel-name', f'regex:{regex}', '--launch-count', '1', '--force-overwrite', '--export', prefix, *app])
            else:
                checked_run([profiler, 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none', '--stats=false',
                             '--force-overwrite=true', '--output', prefix, *app])
                checked_run([profiler, 'export', '--type=sqlite', '--force-overwrite=true', '--output', expected[1], expected[0]])
                reports = 'cuda_api_sum' if case.study == 'allocations' else 'cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum'
                checked_run([profiler, 'stats', '--report', reports, expected[1]])
            if any(not path.is_file() or path.stat().st_size == 0 for path in expected):
                raise RuntimeError('profiler did not generate all expected nonempty reports')
            for source, destination in zip(expected, case.files):
                os.replace(source, destination)
            if case.study == 'allocations':
                allocation_row(case)
            if binary_hash != digest(case.executable):
                raise RuntimeError('executable changed during profiling; capture not marked complete')
            atomic_json(case.marker, dict(version=1, exit_code=0, case=asdict(case), executable_sha256=binary_hash,
                                         files={path.name: digest(path) for path in case.files},
                                         completed_at=datetime.now(timezone.utc).isoformat()))
        except BaseException:
            for source, destination in zip(expected, case.files):
                if source.is_file():
                    os.replace(source, destination)
            print(f'Incomplete capture, no completion marker. Diagnostic files: {staging}', file=sys.stderr, flush=True)
            raise
        else:
            shutil.rmtree(staging)
        if case.study == 'allocations':
            summarize_allocations(case)


def submit(cases, max_jobs, force):
    for command in ('sbatch', 'squeue'):
        if not shutil.which(command):
            raise RuntimeError(f'{command} is not available; submit from the cluster')
    LOGS.mkdir(parents=True, exist_ok=True)
    state_file = LOGS / 'profile_submissions.json'
    with locked(LOGS / '.submit.lock'):
        records = json.loads(state_file.read_text()) if state_file.exists() else []
        if not isinstance(records, list):
            raise ValueError(f'invalid submission state: {state_file}')
        output = subprocess.check_output(['squeue', '--noheader', '--user', str(os.getuid()), '--format=%i|%k'], text=True)
        active, active_ids = {}, set()
        for line in output.splitlines():
            job_id, _, comment = line.strip().partition('|')
            active_ids.add(job_id)
            if comment.startswith(QUEUE_PREFIX):
                active[comment[len(QUEUE_PREFIX):]] = job_id
        for record in records:
            if record['job_id'] in active_ids:
                active[record['key']] = record['job_id']
        previous = max(active.values(), key=int) if active else None
        count = skipped_done = skipped_active = 0
        for case in cases:
            if case.key in active:
                skipped_active += 1
                continue
            if not force and complete(case):
                skipped_done += 1
                continue
            if max_jobs is not None and count >= max_jobs:
                break
            command = ['sbatch', '--parsable', '--export=ALL', '--partition=gpu-excl', '--nodelist=node09',
                       '--nodes=1', '--ntasks=1', f'--cpus-per-task={case.host_threads or 1}', '--exclusive',
                       f'--job-name={case.job_name}', f'--comment={QUEUE_PREFIX}{case.key}', f'--chdir={ROOT}',
                       f'--output={LOGS}/{case.job_name}_%j.out', f'--error={LOGS}/{case.job_name}_%j.err']
            if previous:
                command.append(f'--dependency=afterany:{previous}')
            payload = json.dumps(dict(case=asdict(case), force=force), separators=(',', ':'))
            command += [str(ROOT / 'run_profile_node09.sbatch'), str(ROOT), payload]
            job_id = subprocess.check_output(command, text=True).strip().split(';', 1)[0]
            if not job_id.isdigit():
                raise RuntimeError(f'unexpected sbatch output: {job_id!r}')
            records.append(dict(job_id=job_id, key=case.key, case=asdict(case),
                                submitted_at=datetime.now(timezone.utc).isoformat()))
            atomic_json(state_file, records)
            print(f'Queued {job_id}: {case.job_name}' + (f' (after {previous})' if previous else ''), flush=True)
            previous = job_id
            count += 1
        print(f'Queued: {count}; skipped completed: {skipped_done}; already queued/running: {skipped_active}.', flush=True)
        if max_jobs is not None and count == max_jobs:
            print('Submission limit reached. Repeat the command to queue further pending cases.', flush=True)
        print(f'Logs: {LOGS}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    heat = sub.add_parser('heat', help='run heat captures directly in sequence')
    heat.add_argument('mode', nargs='?', choices=('all', 'ncu', 'nsys'), default='all')
    heat.add_argument('--variant', choices=('sync', 'async', 'task'))
    heat.add_argument('--toolchain', choices=tuple(TOOLS))
    heat.add_argument('--force', action='store_true', help='repeat completed captures')
    alloc = sub.add_parser('allocations', help='run the GCC allocation study directly')
    alloc.add_argument('--steps', type=positive, choices=(500, 1000, 1500))
    alloc.add_argument('--force', action='store_true')
    alloc.add_argument('--summarize-existing', action='store_true',
                       help='read existing reports without rerunning profiles or creating success markers')
    queue = sub.add_parser('submit', help='queue one sequential Slurm job per capture')
    queue.add_argument('selection', nargs='?', choices=('all', 'ncu', 'nsys', 'allocations'), default='all')
    queue.add_argument('--max-jobs', type=positive, help='maximum NEW jobs submitted per invocation')
    queue.add_argument('--force', action='store_true', help='repeat completed captures; active jobs are still skipped')
    single = sub.add_parser('run-case', help=argparse.SUPPRESS)
    single.add_argument('payload')
    args = parser.parse_args()
    try:
        if args.action == 'run-case':
            payload = json.loads(args.payload)
            run_case(Case(**payload['case']), force=payload.get('force', False))
            return 0
        config = settings()
        if args.action == 'allocations' and args.summarize_existing:
            case = cases_for('allocations', config)[0]
            summarize_allocations(case, existing=True)
            return 0
        if args.action == 'submit':
            submit(cases_for(args.selection, config), args.max_jobs, args.force)
            return 0
        cases = cases_for(args.mode, config) if args.action == 'heat' else cases_for('allocations', config)
        if args.action == 'heat':
            cases = [case for case in cases if case.study == 'heat'
                     and (args.variant is None or case.variant == args.variant)
                     and (args.toolchain is None or case.toolchain == args.toolchain)]
        else:
            cases = [case for case in cases if args.steps is None or case.steps == args.steps]
        failures = []
        for case in cases:
            try:
                run_case(case, args.force)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                failures.append(case.job_name)
                print(f'FAILED: {case.job_name}: {error}', file=sys.stderr, flush=True)
        if failures:
            print('\nProfiling failures:\n  ' + '\n  '.join(failures), file=sys.stderr)
        return int(bool(failures))
    except (OSError, ValueError, RuntimeError, KeyError, argparse.ArgumentTypeError,
            sqlite3.Error, subprocess.CalledProcessError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
