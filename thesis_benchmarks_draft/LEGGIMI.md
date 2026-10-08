# Stato dei benchmark — documento italiano

`benchmark_attuali.tex` è un documento autonomo ispirato a `/home/fradantu21/thesis/benchmark.tex`.
Classe, preambolo, margini, interlinea, titolo e autore sono mantenuti identici all’esempio. Non sono stati aggiunti pacchetti. Tutte le immagini hanno percorsi relativi.

## Materiali

- `plots/`: sei PNG copiati senza modifica dai grafici esistenti del progetto.
- `plot_sources.csv`: mappa ciascuna copia al percorso originale del progetto.
- `kernel_means_q1q3.csv`: medie di `kernel_ms` ricalcolate dai CSV locali per OpenMP, 128 team, 128/256 thread, 100 campioni, 10 warmup. Il campo count indica i campioni mantenuti dopo la selezione inclusiva Q1–Q3.

## Provenienza e limiti

Il documento descrive i soli otto kernel attualmente registrati. Le conclusioni sulle versioni GCC e Clang sono specifiche per configurazione e riportano anche le eccezioni. I confronti temporali non isolano compilatore e runtime. Si segnala il mancato supporto Clang 14 al costrutto target teams loop usato nel progetto.

I dati storici tiled_gemm non garantiscono l’esecuzione dell’attuale sorgente con allocator. Il confronto Clang 22 contiene questi dati storici e li segnala nella didascalia; non è una prova di supporto dell’allocator. La documentazione del report registra anche la precedente normalizzazione dei nomi NVCC senza ricompilazione delle misure storiche gemm_simd/loop_gemm.

Non sono stati generati nuovi grafici né eseguiti compilazioni TeX, test, build o benchmark. L’analisi legge esclusivamente sorgenti, documentazione e CSV già presenti localmente. Destinazione proposta: `/home/fradantu21/thesis/benchmark_attuali/`; la copia esterna richiede l’approvazione del filesystem.

## Aggiornamento dopo i job batch

Rigenerati i riepiloghi, trace e confronti che coinvolgono vector_add, loop_gemm e tiled_gemm_shared. Tutti gli otto kernel attivi hanno CSV. Restano assenti loop_gemm per Clang 14 (otto configurazioni, direttiva non supportata) e Clang 22 a N=2048 (128/256 thread). GCC 16 tiled_gemm_shared ora copre tutte le dimensioni. Dettaglio in missing_config_data.csv. Aggiornate le medie Q1–Q3. Nessun build, benchmark o compilazione TeX eseguito.

I log Slurm 720398/720399 identificano l’interruzione prima di Clang 22: lo sweep richiedeva il loop non disponibile per Clang 14. La configurazione ora esclude Clang 14; le sole configurazioni richieste ancora mancanti sono Clang 22 a N=2048, t128/t256.
