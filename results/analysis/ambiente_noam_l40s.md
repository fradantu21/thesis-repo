# Ambiente sperimentale: Noam e NVIDIA L40S

Informazioni ricavate dagli output forniti dall'utente e dai preset del
repository, per la descrizione dell'ambiente nel capitolo 4.

## Host

- Architettura: x86_64.
- Processori: 2 × AMD EPYC 9534, ciascuno con 64 core e 2 thread per core.
- Totale: 128 core e 256 thread hardware.
- Organizzazione NUMA: 2 nodi, come riportato da `lscpu`.

## GPU e collegamento

- GPU installate: 2 × NVIDIA L40S.
- Driver NVIDIA: 555.42.02.
- Memoria rilevata per GPU da `nvidia-smi`: 46.068 unità da 1.048.576 byte,
  corrispondenti a circa 48,3 GB decimali.
- GPU utilizzata nei benchmark: indice fisico 1, bus PCI `00000000:C1:00.0`.
  Con `CUDA_VISIBLE_DEVICES=1`, essa è visibile come dispositivo logico 0;
  `OMP_DEFAULT_DEVICE=0` seleziona tale dispositivo per OpenMP.
- Collegamento PCIe massimo rilevato per la GPU 1: generazione 4, larghezza
  ×16. La banda teorica corrispondente è circa 31,5 GB/s per direzione.
- Al momento dell'interrogazione il collegamento corrente era generazione 1,
  ×16. La lettura è compatibile con la riduzione della velocità a dispositivo
  inattivo; la generazione effettiva durante i benchmark non è stata misurata.

## Compilatori e build

- CUDA Toolkit / NVCC: 12.9.86, come riportato da `nvcc --version`.
- NVIDIA HPC SDK / `nvc++`: 26.5-0, con target host riportato `znver4`.
- `g++` disponibile nella shell interrogata: Ubuntu GCC 12.3.0. L'output
  della shell, da solo, non verifica quale percorso sia stato usato dalla
  build già eseguita.
- Architettura GPU dei preset: `sm_89`.
- Preset CUDA `cuda-sm89`: flag `-O3 -DNDEBUG`; compilatore CUDA `nvcc` e
  compilatore host `g++`, salvo eventuali override in fase di configurazione.
- Preset OpenMP `openmp-nvhpc-sm89`: flag
  `-O3 -DNDEBUG -Mfma -mp=gpu -gpu=cc89`.
- Variante NVHPC dei trasferimenti con memoria pinned: aggiunge
  `-gpu=mem:separate:pinnedalloc` in compilazione e linking.

I flag elencati sono quelli presenti nei preset del repository; eventuali
override usati nelle build vanno verificati nei rispettivi file CMake sul
server. I benchmark L40S sono eseguiti direttamente, senza Slurm, secondo
la procedura descritta nel repository.

## Provenienza

- `lscpu`: modello, numero di socket, core, thread e nodi NUMA.
- `nvidia-smi --query-gpu=name,driver_version,memory.total,pci.bus_id --format=csv`:
  GPU, driver, memoria e bus PCI.
- `nvidia-smi --query-gpu=index,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv`:
  configurazione PCIe osservata e massima supportata.
- `nvcc --version`, `nvc++ --version`, `g++ --version`: versioni dei
  compilatori disponibili nella shell.
- `CMakePresets.json`: architettura, variabili di selezione GPU e flag
  configurati nei preset del progetto.
- `kernels/transfer_kernel_nvhcp/CMakeLists.txt`: flag aggiuntivo della
  variante NVHPC pinned.
