# Compilare ed eseguire miniLB con AdaptiveCpp

Queste istruzioni riassumono le modifiche applicate per configurare, compilare
ed eseguire miniLB in questo ambiente.

## Requisiti e stato verificato

- È disponibile AdaptiveCpp (`acpp`); non è necessario installare oneAPI per
  questa procedura.
- La configurazione provata usa `BGK_DEBUG_HOST_QUEUE=ON`: esegue i kernel
  sulla coda host, quindi è una prova CPU, non un test di prestazioni GPU.
- `acpp-info` ha rilevato una GPU AMD `gfx900` tramite HIP, ma la compilazione
  HIP non è riuscita: il toolchain ROCm/Clang installato non trova `<cmath>`.
  Perciò l'esecuzione GPU non è stata verificata.
- La build CPU e una simulazione breve sono state verificate con successo.

## Configurare e compilare

Dalla radice della repository:

```bash
cmake -S . -B build-acpp \
  -DCMAKE_CXX_COMPILER=acpp \
  -DSYCL_IMPL=AdaptiveCpp \
  -DCMAKE_BUILD_TYPE=Release \
  -DBGK_USE_CASE=LDC \
  -DBGK_PRECISION=SINGLE \
  -DBGK_KERNEL_TYPE=FUSED \
  -DOPERATOR=BGK \
  -DBGK_DEBUG_HOST_QUEUE=ON

cmake --build build-acpp --parallel 4
```

`OPERATOR` accetta `BGK` o `MRT` (anche in minuscolo); CMake definisce
rispettivamente la macro `BGK` o `MRT`. Per selezionarlo tramite `run.bash`,
impostare la variabile d'ambiente, ad esempio `OPERATOR=mrt ./run.bash`.

In CMake è stato corretto il collegamento alle dipendenze: la versione di
mdspan scaricata esporta `mdspan::mdspan` (non `std::mdspan`), e le dipendenze
ora sono collegate tramite i loro target CMake.

## Input ed esecuzione

Il programma legge `bgk.input` dalla directory di lavoro corrente e scrive lì
anche i risultati. Un esempio per una simulazione breve:

```text
  lx=100
  ly=100
  svisc=0.100
  u0=0.1
  itfin=100
  ivtim=10
  isignal=10
  itsave=40000
  icheck=10
  irestart=0
  init_v=0
  ipad=0
```

Assicurarsi che `ivtim` sia minore o uguale a `itfin`: `ivtim` determina ogni
quante iterazioni vengono scritti gli snapshot VTK. Per esempio, con
`itfin=100` e `ivtim=50000` si ottiene il file iniziale, ma nessuno snapshot
periodico durante il ciclo.

Esecuzione dalla cartella usata per gli output:

```bash
cd build-acpp/run
../bgk2dSYCL
```

I file `.vtk` si trovano quindi in `build-acpp/run/`. In ParaView aprire, ad
esempio, `tec_xy.100.vtk`, premere **Apply**, poi **Reset Camera**. Nel menu
**Coloring**, selezionare `u` o `w` per visualizzare le componenti di velocità;
`rho` tende a essere quasi uniforme in questo caso.

## Correzioni applicate

- In `CMakeLists.txt`, sostituito il riferimento al target inesistente
  `std::mdspan` con il target effettivamente esportato `mdspan::mdspan`;
  aggiunto il collegamento esplicito a `frozen::frozen`.
- In `storage.cc`, sostituito `sycl::host_selector_v` con
  `sycl::host_selector{}` per compatibilità con la versione di AdaptiveCpp
  installata.
- In `input.cc`, inizializzato `u_inflow` a zero quando non è specificato.
- In `setup.cc`, spostato `check_case()` dopo la lettura dell'input, così i
  controlli usano i valori inizializzati.
- Nei writer VTK binari, corretto l'ordine dei byte al formato big-endian
  richiesto dal VTK legacy e aggiunti i separatori newline tra i blocchi
  binari e le intestazioni degli array. La conversione è condivisa in
  `include/bgk2d/vtk_binary_utils.hh`.

## Limite GPU noto

La configurazione CPU sopra non usa la GPU. Per abilitare HIP occorre prima
risolvere la compatibilità tra AdaptiveCpp, Clang e ROCm di questa installazione;
in particolare, la prova HIP si è fermata perché l'header `<cmath>` non era
disponibile nel passaggio di compilazione per `gfx900`. Non considerare la
presenza della GPU in `acpp-info` come prova che l'eseguibile sia stato
compilato o avviato sulla GPU.
