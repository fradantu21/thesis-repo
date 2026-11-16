# Confronto delle conclusioni A30 e L40S

Analisi del 5 novembre 2026. Cinque gruppi esaminati separatamente: trasferimenti
(pageable, pinned CUDA e pinned NVHPC), vector addition, GEMM di base
(naive/SIMD/loop), tiled GEMM, heat diffusion (float/double/async/task).

Valori ricontrollati il 7 novembre 2026 mediante un ricalcolo indipendente
dai 2.553 CSV originali A30/L40S usati nell'aggregazione. Le mediane e i
quantili salvati nel JSON coincidono con il ricalcolo; anche i valori delle
cinque tabelle originarie sono corretti. Il confronto asincrono fra i due
sistemi è riportato esplicitamente nella sezione Heat diffusion.

## Metodo e copertura

Sono stati letti tutti i 980 CSV sm89: 196 configurazioni, ciascuna con cinque
batch completi da 20 campioni. Tutte le righe riportano correct=true e tempi
finiti non negativi. Non manca alcuna configurazione prevista dai 13 YAML L40S.
I valori qui riportati sono mediane delle cinque mediane dei batch. I confronti
usano le stesse dimensioni e impostazioni, salvo le differenze esplicitate.
La differenza di versione NVCC non viene analizzata, come richiesto.

L'aggregazione di riferimento e i percorsi di tutti i CSV utilizzati sono in
[l40s_summary_20261105.json](l40s_summary_20261105.json). I dati async/task A30
con schema storico sono interpretati come dal loader del progetto:
allocation_ms rappresenta enqueue_ms e l'allocazione fisica non è misurata.
Non vengono sommate enqueue_ms e kernel_ms. Per calcolo più trasferimenti si
sommano le fasi per singolo campione e poi si applica l'aggregazione a batch.

Le sole configurazioni incomplete nel sottoinsieme sm80 letto sono naive GEMM
N=512/t8 CUDA e NVHPC; sono escluse dai confronti qui riportati. Nessuna
incompletezza riguarda sm89 o i confronti standard t128/t256/t512.

## Trasferimenti

Rimane molto inferiore il tempo di allocazione device misurato da NVHPC:
circa 0,001 ms contro 2,10 ms CUDA sui due buffer piccoli e 477,15 ms CUDA
sul buffer nominale da 23 GB. I tempi di allocazione device sono simili tra
pageable e pinned per la stessa toolchain. Il pinning host è fuori da questa
metrica, quindi il confronto non include l'intero costo di preparazione host.

Sulla L40S il pinned migliora entrambe le direzioni a tutte le dimensioni per
CUDA e NVHPC. Non si trasferisce la conclusione A30 di beneficio CUDA limitato
al buffer da 512 MB. NVHPC mantiene il beneficio del pinning, ma con speedup
circa 1,09–1,28 volte, meno dei circa 1,7–1,9 osservati su A30.

Tempi sulla L40S per il buffer nominale da 23 GB:

| Toolchain | Memoria host | HtoD (ms) | DtoH (ms) |
|---|---|---:|---:|
| CUDA | Pageable | 1062.98 | 1267.32 |
| CUDA | Pinned | 922.89 | 974.77 |
| NVHPC | Pageable | 1061.38 | 1127.63 |
| NVHPC | Pinned | 922.86 | 974.53 |

Con pinned, CUDA e NVHPC convergono quasi esattamente sui buffer grandi.
Non emerge una toolchain sempre migliore in ogni direzione/dimensione.
Il nuovo buffer da 47 GB non ha un riferimento A30 equivalente.
Le dimensioni storiche nominali 512 MB/1 GB/23 GB corrispondono rispettivamente
ai byte 536870912/1073741824/24696061952; 47 GB corrisponde a 47000000000 byte.

Le bande pinned raggiungono circa 27 GB/s. Il limite teorico PCIe 3.0 x16
usato per l'altro sistema non è applicabile: non sono disponibili nei CSV
CPU, topologia NUMA e collegamento PCIe effettivamente negoziato della nuova
macchina. I miglioramenti dei trasferimenti riguardano il sistema host/device.

## Vector addition

Rimangono il beneficio del passaggio da 128 a 256 thread e la vicinanza tra
CUDA e NVHPC sul vettore massimo. Il vantaggio dei thread aggiuntivi è però
inferiore a quello A30. Sulla L40S CUDA è più rapida nel kernel in tutti i sei
casi; il divario relativo si riduce aumentando la dimensione.

Tempi sulla L40S con 67.108.864 elementi e 256 thread:

| Toolchain | Kernel (ms) | HtoD (ms) | DtoH (ms) | Calcolo più copie (ms) |
|---|---:|---:|---:|---:|
| CUDA | 1.346 | 28.186 | 12.494 | 42.020 |
| NVHPC | 1.395 | 21.728 | 12.480 | 35.621 |

Il kernel NVHPC è circa il 3,65% più lento di CUDA, ma includendo le copie
NVHPC completa l'operazione più rapidamente. Rimane quindi essenziale
separare il confronto del kernel da quello dell'intera operazione.
La bassa intensità aritmetica deriva dall'algoritmo; i soli tempi non provano
che la banda disponibile sia saturata.

## GEMM naive, SIMD e loop

CUDA rimane generalmente più rapida di NVHPC nel naive. Le tre varianti CUDA
riutilizzano lo stesso kernel e i loro tempi restano quasi identici.
Non persiste il plateau NVHPC tra 256 e 512 thread: a N=2048 il naive L40S
passa da 18,465 a 9,528 ms, migliorando di circa 1,94 volte; A30 passava
soltanto da 57,401 a 54,982 ms.

I nuovi tempi NVHPC SIMD sono molto peggiori del naive. Loop rimane anch'esso
molto più lento del naive e peggiora aumentando i thread richiesti.
A N=2048:

| Thread richiesti | CUDA naive (ms) | NVHPC naive (ms) | NVHPC SIMD (ms) | NVHPC loop (ms) |
|---:|---:|---:|---:|---:|
| 128 | 19.080 | 36.714 | 358.174 | 269.135 |
| 256 | 9.872 | 18.465 | 482.133 | 447.972 |
| 512 | 6.405 | 9.528 | 902.329 | Non configurato |

**Limite di provenienza SIMD:** il posizionamento della direttiva SIMD e
collapse(2) erano stati modificati senza rieseguire tutti i benchmark A30.
I CSV non contengono hash del sorgente. L'inversione è presente nei dati,
ma non dimostra un effetto della sola architettura a codice identico.

## Tiled GEMM

CUDA mantiene un vantaggio del tiling, ma meno marcato. NVHPC mantiene un
vantaggio rispetto al proprio naive a 128 thread e un rallentamento a 256.

| Sistema | Toolchain | Thread | Naive (ms) | Tiled shared (ms) | Speedup naive/tiled |
|---|---|---:|---:|---:|---:|
| A30 | CUDA | 256 | 52.214 | 16.998 | 3.072× |
| A30 | NVHPC | 128 | 112.376 | 62.992 | 1.784× |
| A30 | NVHPC | 256 | 57.401 | 114.643 | 0.501× |
| L40S | CUDA | 256 | 9.872 | 6.880 | 1.435× |
| L40S | NVHPC | 128 | 36.714 | 28.102 | 1.306× |
| L40S | NVHPC | 256 | 18.465 | 23.249 | 0.794× |

Cambia il comportamento assoluto NVHPC al crescere dei thread: il tiled
L40S migliora da 28,102 a 23,249 ms passando da 128 a 256, mentre A30
peggiorava da 62,992 a 114,643 ms. A 256 il naive migliora ancora di più,
perciò il tiling resta svantaggioso rispetto a esso.

Le varianti CUDA tiled con allocatore/shared riutilizzano lo stesso sorgente
e hanno tempi quasi identici. Non ci sono dati NVHPC della variante con
allocatore, esclusa dalla configurazione, né tiled L40S a 512 thread.
Non si può quindi verificare qui la preferenza tra 256 e 512 del tiled.

## Heat diffusion

In FP32 CUDA rimane più rapida di NVHPC. Sulla L40S si conferma che l'asincronia
ha un vantaggio relativo maggiore sulle griglie piccole: con 256 thread lo speedup
sincrono/asincrono passa da 2,60 a 1,07 per CUDA e da 1,73 a 1,05 per NVHPC,
andando da N=256 a N=2048.

I tempi assoluti della versione asincrona sono differenti sui due sistemi.
Il confronto seguente usa 128 blocchi/team, 256 thread richiesti e 1000 passi.
La metrica è kernel_ms: l'intervallo dell'evoluzione misurato dall'host,
comprensivo dell'invio e dell'attesa finale, esclusi allocazione e trasferimenti.
Lo speedup fra sistemi è calcolato come tempo A30 diviso tempo L40S; è distinto
dallo speedup sincrono/asincrono discusso sopra.

| N | Toolchain | Async A30 (ms) | Async L40S (ms) | Speedup A30/L40S |
|---:|---|---:|---:|---:|
| 256 | CUDA | 5.111 | 2.362 | 2.163× |
| 256 | NVHPC | 10.381 | 4.044 | 2.567× |
| 512 | CUDA | 10.831 | 5.242 | 2.066× |
| 512 | NVHPC | 16.521 | 7.491 | 2.206× |
| 1024 | CUDA | 35.776 | 16.461 | 2.173× |
| 1024 | NVHPC | 46.116 | 21.636 | 2.131× |
| 2048 | CUDA | 163.676 | 61.495 | 2.662× |
| 2048 | NVHPC | 223.072 | 78.576 | 2.839× |

I task NVHPC con quattro thread host rimangono meno convenienti dell'async.
A N=2048/t256 sulla L40S il sincrono richiede 82,295 ms, l'async 78,576 e i task
83,266. Il loro breve enqueue non elimina il costo di completamento.
Il riferimento CUDA con task riutilizza il codice CUDA dell'async: sono comunque
esecuzioni misurate separatamente. L'equivalenza del codice non implica tempi
identici, né fra queste varianti né fra A30 e L40S.
Il tempo di invio CUDA rimane quasi costante con N; quello NVHPC async
rimane vicino all'intera evoluzione.

La conclusione quantitativa sulla doppia precisione cambia nettamente.
A N=2048 e 256 thread, per la versione sincrona:

| Sistema | Toolchain | Float (ms) | Double (ms) | Rapporto double/float |
|---|---|---:|---:|---:|
| A30 | CUDA | 171.341 | 213.012 | 1.243× |
| A30 | NVHPC | 229.215 | 266.989 | 1.165× |
| L40S | CUDA | 65.554 | 340.204 | 5.190× |
| L40S | NVHPC | 82.295 | 333.656 | 4.054× |

L40S migliora molto in float, ma in questi casi è più lenta di A30 in double.
NVHPC supera leggermente CUDA in double sulla griglia massima. La differenza
è coerente con il throughput relativo FP64/FP32 delle architetture, ma non
isola quantitativamente il contributo dell'aritmetica alle durate della mini-app.
NVIDIA indica circa 1:2 per A30 e 1:64 per L40S.

Cambia anche la sensibilità ai thread: nell'async NVHPC a N=2048, il passaggio
256→512 riduce 78,576→43,694 ms sulla L40S, mentre A30 mostrava
223,072→221,030 ms. Il sincrono L40S non ha un caso a 512 thread.

## Limiti delle conclusioni

- Sono misure di due sistemi, con CUDA e NVHPC. Non ci sono GCC, Clang o misure
  CPU del nuovo sistema; le relative conclusioni non vengono estese.
- Non vengono trasferite alla L40S le cause individuate con Nsight su A30
  (registri, occupancy, shared fisica, barriere) senza profiling sm89.
- Gli IQR descrivono la dispersione delle cinque mediane dei batch, non
  intervalli di confidenza. Non sono stati eseguiti test statistici o misure nuove.
- Non sono stati modificati la tesi, le configurazioni o i dati raw.

## Fonti e tracciabilità

- Dati originali: results/raw/sm80 e results/raw/sm89, limitatamente a CUDA e
  NVHPC. Tutti i percorsi esatti, mediane dei batch e quantili sono nel JSON
  associato, senza modifiche agli originali.
- Configurazioni: configs/*_l40s.yaml e corrispondenti configs/*_a30.yaml.
- Metodo di aggregazione: plotting/data.py e plotting/plots.py.
- Conclusioni confrontate: /home/fradantu21/thesis/main/Benchmark.tex e
  /home/fradantu21/thesis/main/Mini-app.tex, letti il 5 novembre 2026.
- [NVIDIA A30: specifiche FP32/FP64](https://www.nvidia.com/en-us/data-center/products/a30-gpu/).
- [NVIDIA: FP Optimization Guide, throughput FP64/FP32 L40S](https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/fp/fp_optimization_guide.html).
- [NVIDIA Ada architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-v2.1.pdf).
