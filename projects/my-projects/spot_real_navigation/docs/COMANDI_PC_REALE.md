# Procedura sul PC degli esperimenti — senza bisogno della chat

Questa guida parte da Ubuntu 22.04, ROS 2 Humble e driver di Spot/ZED già installati.
Il programma non richiede Isaac Sim. I comandi si eseguono sul PC collegato alla
ZED via USB e alla rete di Spot. I nomi dei topic/launch cambiano con il driver:
prima li individuiamo, poi li salviamo una volta nel YAML.

## 1. Trasferire ed estrarre

Copiare `spot_real_navigation.tar.gz` e il suo `.sha256` con chiavetta, Drive o scp.
Esempio da un altro computer verso un PC Linux accessibile via SSH:

```bash
scp spot_real_navigation.tar.gz NOME_UTENTE@IP_PC:~/
```

Sul PC degli esperimenti, supponendo il file in Download/Scaricati, spostarlo nella
home con il file manager, poi:

```bash
cd ~
tar -xzf spot_real_navigation.tar.gz
cd ~/spot_real_navigation
```

Il checksum contiene il percorso originale: per confrontarlo senza quel percorso:

```bash
sha256sum ~/spot_real_navigation.tar.gz
cat ~/spot_real_navigation.tar.gz.sha256
```

Devono coincidere i 64 caratteri iniziali. Non occorre copiare replay, simulatori,
USD, cartelle di training o checkpoint interi: i due actor e DINO sono inclusi.

## 2. Preparare Python senza cambiare le librerie di sistema

Collegarsi a Internet per questa installazione iniziale. Tutte le librerie nuove
vengono messe in `.venv/`; non usare `sudo pip` e non aggiornare il Python di ROS.

```bash
cd ~/spot_real_navigation
source /opt/ros/humble/setup.bash
python3 --version
nvidia-smi
bash scripts/setup_env.sh
source scripts/activate.sh
python3 -c 'import torch; print(torch.__version__); print("CUDA disponibile:", torch.cuda.is_available())'
python3 scripts/check_offline.py --device cpu
python3 scripts/check_offline.py --device cuda:0 --with-dino
python3 -m pytest -q
```

Se `venv`/`pip` mancano, far installare i pacchetti di sistema senza toccare i driver:

```bash
sudo apt-get install python3.10-venv python3-pip
```

Se mancano i pacchetti ROS richiesti:

```bash
sudo apt-get install ros-humble-tf2-ros ros-humble-tf2-tools ros-humble-message-filters ros-humble-visualization-msgs
```

Non è necessario `cv_bridge`: il nostro adapter converte direttamente i buffer
dei messaggi Image in NumPy, gestendo anche padding e ordine dei byte.
Se torch/transformers mostrano incompatibilità CUDA o torchvision, leggere la
sezione problemi prima di modificare l'ambiente che controlla Spot.

Lo script installa PyTorch 2.7.0 e torchvision 0.22.0 CUDA 12.8, come nell'ambiente
usato per la verifica DINO, senza cambiare il driver NVIDIA. Se quel PC ha un
driver precedente/non compatibile, scegliere con chi lo gestisce una build
supportata dalla sua GPU. Ad esempio, per una GPU supportata da CUDA 11.8:

```bash
SPOT_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118 bash scripts/setup_env.sh
```

Le build disponibili sono documentate da PyTorch:
https://pytorch.org/get-started/previous-versions/#v270 . Non cambiare alla cieca
driver o SDK ZED per adattarli a Python. Ripetere sempre `check_offline.py --with-dino`.

## 3. Preparare ogni terminale

In OGNI terminale usato per questo progetto:

```bash
cd ~/spot_real_navigation
source scripts/activate.sh
```

Se i driver sono in workspace locali, aggiungere anche i loro `install/setup.bash`
effettivi, comunicati dalla dottoranda. Esempio di forma, **non un percorso reale**:

```bash
source /PERCORSO_WORKSPACE_SPOT/install/setup.bash
source /PERCORSO_WORKSPACE_ZED/install/setup.bash
```

Driver e programma devono usare lo stesso `ROS_DOMAIN_ID`. Verificare:

```bash
printenv ROS_DOMAIN_ID
printenv RMW_IMPLEMENTATION
```

Se non è impostato, il dominio normalmente è 0; non cambiarlo unilateralmente.
Usare il valore già adottato dal laboratorio. Nessuna variabile `/clock` o
`use_sim_time` è necessaria sul robot reale: i timestamp devono essere reali e coerenti.

## 4. Avviare i driver già funzionanti

Collegare la ZED alla porta USB3 del PC. Controllare riconoscimento e pacchetti:

```bash
lsusb
ros2 pkg list | grep -Ei 'spot|zed'
ros2 node list
ros2 topic list -t
```

Se i driver sono già attivi, non avviarne un'altra copia. Se non lo sono, usare
il comando già usato in laboratorio. Per individuare i launch installati:

```bash
ros2 pkg prefix zed_wrapper
ros2 pkg prefix spot_driver
```

Se questi nomi esistono, i file sono sotto il prefisso appena stampato:
`share/zed_wrapper/launch/` e `share/spot_driver/launch/`. Per vedere gli argomenti:

```bash
ros2 launch zed_wrapper zed_camera.launch.py --show-args
ros2 launch spot_driver spot_driver.launch.py --show-args
```

Per le prove a robot fermo e per la navigazione, avviare il wrapper ZED2 con
la configurazione del progetto. Eseguire il launch una sola volta:

```bash
cd ~/spot_real_navigation
bash scripts/launch_zed.sh
```

Lo script imposta `enable_ipc:=false` per ottenere le TF interne statiche e
carica `config/zed.yaml`, che limita la pubblicazione di RGB e depth a 15 Hz.
`config/hardware.yaml` e `config/hardware_bench.yaml` impostano a 500 ms
l'età massima di RGB, depth e odometria. La durata massima di un comando
della policy è configurata separatamente a 500 ms.

Il launch Spot richiede la configurazione/credenziali del laboratorio. Non sono
incluse nell'archivio. Annotare qui i comandi effettivamente funzionanti per poter
ripetere la prova senza assistenza:

```text
Workspace Spot da source:
Workspace ZED da source:
Launch Spot:
Launch ZED:
ROS_DOMAIN_ID:
Procedura per claim/lease, E-stop, accensione motori e stand:
Procedura per arrestare/rilasciare il controllo:
Timeout comandi del driver, valore e come è stato verificato:
```

Il nostro programma **non esegue automaticamente** questi servizi. Prima delle
prove con movimento il robot deve essere in piedi e il driver deve avere il
controllo secondo la procedura già conosciuta da chi gestisce Spot.

## 5. Individuare e salvare topic, frame e nomi dei giunti

Lasciare i driver accesi. In un nuovo terminale preparato come al punto 3:

```bash
bash scripts/discover_ros.sh
python3 scripts/configure_ros.py
```

Il secondo comando è una procedura interattiva: scegliere il numero del topic
appropriato fra quelli trovati. Non pubblica comandi. Chiede:

1. RGB **rettificato a colori** della ZED, non un'immagine delle camere interne di Spot.
2. Depth **registrata sulla stessa RGB**, non disparity o cloud di punti.
3. CameraInfo della stessa camera rettificata.
4. Odometry di Spot, con posa del corpo in odom.
5. JointState con velocità e coppie delle 12 articolazioni delle zampe.
6. Topic di comando velocità del driver Spot: verificarlo con la configurazione del driver.

Salva `config/hardware.yaml`, ricava frame dai messaggi e chiede di confermare i
12 nomi dei giunti. I campi `*_verified` rimangono false. Conserva il file precedente
come `config/hardware.before_setup.yaml`. Non inventa il montaggio della ZED.

Se non si riesce a usare la procedura, modificare direttamente il file:

```bash
nano config/hardware.yaml
```

Per analizzare un topic, sostituire `/TOPIC_REALE` con quello trovato:

```bash
ros2 topic info /TOPIC_REALE --verbose
ros2 topic type /TOPIC_REALE
ros2 interface show sensor_msgs/msg/JointState
ros2 topic echo /TOPIC_REALE --once
```

Per le immagini evitare `echo` dell'intero buffer; visualizzarle con rqt:

```bash
ros2 run rqt_image_view rqt_image_view
```

Se rqt non è installato: `sudo apt-get install ros-humble-rqt-image-view`.
Per le frequenze, ogni comando resta attivo finché non si preme Ctrl+C:

```bash
ros2 topic hz /TOPIC_RGB_REALE
ros2 topic hz /TOPIC_DEPTH_REALE
ros2 topic hz /TOPIC_ODOM_REALE
ros2 topic hz /TOPIC_JOINT_STATES_REALE
```

RGB/depth devono fornire nuovi frame ad almeno 5 Hz, preferibilmente più rapidi.
Odom e JointState devono arrivare regolarmente; una frequenza alta dei giunti
rende più affidabile l'integrazione dell'energia. Messaggi senza effort non bastano.
Non sostituire torques mancanti con zero: vedere `CONTRATTO_INPUT.md`.

## 6. Verificare TF e montaggio della ZED

Devono esserci una posa odom→body e una trasformazione body→camera optical.
Con i NOMI REALI dei frame, senza parentesi o simboli di esempio:

```bash
ros2 run tf2_ros tf2_echo ODOM_REALE BODY_REALE
ros2 run tf2_ros tf2_echo BODY_REALE CAMERA_OPTICAL_REALE
ros2 run tf2_tools view_frames
```

Ctrl+C per uscire da `tf2_echo`. `view_frames` crea uno schema TF. Se il nome
camera contiene `optical`, normalmente x è destra, y giù, z avanti; verificarlo.
Non scambiare il frame ottico con il frame `camera_link`.

**Una sola sorgente della posa globale:** qui usiamo l'odometria di Spot. La ZED
può pubblicare a sua volta odom→camera_link e map→odom: non devono confliggere
con Spot e con il collegamento fisso body→ZED. Controllare i parametri del nodo ZED:

```bash
ros2 param list /NODO_ZED_REALE
ros2 param get /NODO_ZED_REALE pos_tracking.publish_tf
ros2 param get /NODO_ZED_REALE pos_tracking.publish_map_tf
```

Se quei parametri esistono e le TF sono in conflitto, disabilitare queste due
pubblicazioni nel file di configurazione/launch del wrapper e riavviare solo la
ZED. Mantenere le trasformazioni statiche interne della camera: il percorso
body→base ZED→optical deve restare completo. Non combinare due odometrie
indipendenti assegnando loro gli stessi nomi di frame. Riferimento:
https://docs.stereolabs.com/docs/integrations/ros-2/zed-stereo-node .

Se manca solo il collegamento body→base della ZED, misurare posizione e orientamento
del montaggio. Il wrapper spesso fornisce già camera_link→optical. Pubblicare una
sola trasformazione statica del montaggio, lasciando questo comando in un terminale:

```bash
ros2 run tf2_ros static_transform_publisher \
  --x X_MISURATO --y Y_MISURATO --z Z_MISURATO \
  --roll ROLL_RAD --pitch PITCH_RAD --yaw YAW_RAD \
  --frame-id BODY_REALE --child-frame-id BASE_ZED_REALE
```

I segnaposto vanno sostituiti con numeri e nomi misurati; non usare tutti zeri per
far sparire l'errore. Non creare una seconda TF se il driver la pubblica già.
Confermare segni: body x avanti, y sinistra, z su; angoli in radianti.

Nel YAML completare anche `camera.self_filter_frames` con il corpo e i link delle
zampe presenti nello schema TF. Il filtro esclude sfere di 8 cm attorno ai link,
come nel training, per evitare che il robot finisca nella mappa del terreno.
Esempio di sintassi, **nomi fittizi da sostituire**:

```yaml
self_filter_frames:
  - body_reale
  - link_anca_anteriore_sinistra_reale
  - link_ginocchio_anteriore_sinistra_reale
  # ...gli altri link delle quattro zampe, compresi i piedi se pubblicati
```

Verificare che il filtro rimuova il robot senza cancellare il pavimento circostante;
con montaggio diverso può essere necessario correggere l'elenco/raggio. In caso di
dubbio fare prima solo acquisizione e controllare RGB/depth e TF.

## 7. Controllare gli input SENZA muovere Spot

```bash
python3 run_real.py --profile test12 --check-inputs --seconds 10
```

Atteso: `INPUTS OK` e `FINISHED: inputs_passed`. Salvati RGB di controllo,
depth/intrinseci in `rgbd.npz`, configurazione ed esito. Questo verifica ricezione,
tempi, frame e TF, **non certifica** che la posa della camera o le coppie siano
fisicamente corrette. Il robot non riceve alcun messaggio di velocità.

Usando la cartella stampata dal programma, generare anche il controllo visivo:

```bash
python3 scripts/inspect_rgbd.py results/NOME_CARTELLA_INPUTS
```

Aprire `controllo_rgbd.png`. Mostra RGB, depth e punti proiettati dall'alto: il
pavimento piano deve avere altezza circa pari a meno l'altezza della base. Errori
grossi di verso/altezza indicano una TF o una depth non corretta. Le coppie e le
velocità lette sono salvate anche in `input_values.json`.

Controlli pratici prima di abilitare il movimento:

- Osservare il pavimento: la profondità ha dimensioni plausibili in metri e la
  proiezione è coerente col montaggio. RGB e depth devono descrivere lo stesso pixel.
- Le coordinate del corpo devono cambiare nel verso giusto; ruotando a sinistra
  lo yaw deve crescere. Far eseguire questi movimenti col controllo abituale di Spot.
- L'effort rappresenta davvero coppie in Nm e le velocità sono rad/s. Valori finiti
  o non nulli da soli non lo dimostrano: verificare la definizione del driver.
- Il driver deve arrestare Spot se non riceve più comandi; verificare il suo
  timeout con chi lo gestisce. Il watchdog Python non copre un processo ucciso.

## 8. Provare tutta la pipeline, ancora SENZA movimento

Obiettivo 2 m avanti rispetto alla posa all'avvio, selezionando il modello:

```bash
python3 run_real.py --profile test12 --goal-forward 2 --goal-left 0 --device cuda:0
python3 run_real.py --profile test13 --goal-forward 2 --goal-left 0 --device cuda:0
```

Eseguire un comando alla volta. Terminare con Ctrl+C. Se il robot è fermo, il
programma continua a vedere il goal lontano e finisce dopo la deadline: è normale,
questo non è un test di successo della navigazione. Stampa distanze, comandi
proposti, energia e tempo di calcolo; il topic di velocità NON viene pubblicato.

Per salvare anche i frame originali e le pose della camera (più spazio su disco):

```bash
python3 run_real.py --profile test12 --goal-forward 2 --goal-left 0 --save-rgbd
```

I dati sono dentro `results/`. In RViz2, aggiungere un display Marker sul topic
`/spot_real/goal_marker` e usare il frame odom configurato per vedere il goal.
Il marker è solo una visualizzazione: non invia il goal a Nav2.

## 9. Scegliere come dare il goal

**Relativo alla posa iniziale:** x avanti, y sinistra, entrambi in metri.
Questo viene convertito UNA VOLTA in un punto fisso odom. Se Spot gira, il goal
non si sposta insieme a lui. Esempio 3 m avanti e 1 m a sinistra:

```bash
python3 run_real.py --profile test12 --goal-forward 3 --goal-left 1
```

**Coordinate fisse in odom:** leggere la posa corrente da un singolo messaggio
Odometry, oppure vederla in RViz. Scegliere un punto con coordinate note nello
stesso frame. Esempio punto x=4, y=2:

```bash
python3 run_real.py --profile test13 --goal-odom 4 2
```

Non sono coordinate geografiche né necessariamente coordinate della stanza:
l'origine e l'orientamento dipendono dall'odometria del robot. Se il driver viene
riavviato o l'odom si azzera, riassegnare il goal. Non è necessario conoscere una
mappa prima. La selezione cliccando su una mappa non fa parte di questo runtime.
Non usare entrambe le modalità nello stesso comando.

## 10. Abilitare e poi arrestare il movimento

Dopo i controlli, modificare `config/hardware.yaml`:

```bash
nano config/hardware.yaml
```

Impostare i cinque `safety.*_verified: true` solo dopo le rispettive verifiche.
Completare `self_filter_frames`. Mantenere inizialmente limiti 0.4 m/s e 0.5 rad/s.
Il robot deve essere in piedi e il driver abilitato secondo la procedura del lab.
Non lasciare un altro teleoperatore/nodo a pubblicare sullo stesso comando.
Tenere disponibile l'arresto abituale di Spot.

Questi comandi **muovono Spot**; eseguirne uno solo quando si è pronti:

```bash
python3 run_real.py --profile test12 --goal-forward 2 --goal-left 0 --enable-motion
```

Oppure, con il secondo modello e un goal fisso già verificato:

```bash
python3 run_real.py --profile test13 --goal-odom 4 2 --enable-motion
```

Ctrl+C per terminare: il programma invia velocità fisica zero e salva l'esito.
Arrivo al goal, timeout, errore di dati, inclinazione eccessiva o inferenza troppo
lenta interrompono la missione. Nessuna ripartenza automatica dopo un errore.
Se l'applicazione non risponde, usare l'arresto del robot; non affidarsi a un
terminale bloccato. Il driver deve comunque avere il proprio timeout dei comandi.

La pubblicazione a 20 Hz mantiene l'ultimo comando valido; i nuovi comandi della
policy vengono calcolati a 5 Hz. Il watchdog scade entro 0.5 s e prima se gli input
diventano vecchi. Non è un sistema di evitamento persone/ostacoli certificato.
Non vengono bloccate le rotazioni della policy durante il percorso.

## 11. Risultati, grafici e file da riportare

Ogni lancio stampa `RESULTS: ...` e crea una cartella distinta. Elenco recente:

```bash
ls -td results/*/
```

Usare il nome stampato per generare grafici e tabella:

```bash
python3 scripts/plot_results.py results/NOME_CARTELLA_STAMPATO
```

Output: `percorso.pdf/png` con start, goal e fine; `velocita_energia.pdf/png`;
`REPORT.md` con la tabella. Senza movimento non ci si aspetta un percorso utile.

Conservare **tutta la cartella dell'esperimento**, soprattutto:

| File | Contenuto |
|---|---|
| `config.json` | configurazione completa, profilo, identità dei modelli e argomenti |
| `trajectory.csv` | pose, goal, velocità misurate/proposte/limitate, energia, validità, fase |
| `commands.csv` | velocità realmente pubblicate, anche gli stop del watchdog; vuoto nel dry-run |
| `observations.npz` | input grezzi effettivi della rete e azioni, per ripetere l'inferenza offline |
| `summary.json` | esito e totali |
| `errors.log` | dettagli di eventuali errori |
| `rgb.png`, `rgbd.npz`, `frames/` | acquisizioni, quando richieste |

Per riaverli su un altro computer, usare chiavetta/Drive o copiare ricorsivamente:

```bash
scp -r NOME_UTENTE@IP_PC:~/spot_real_navigation/results ./risultati_spot_reale
```

Il confronto energetico fra percorsi va fatto su missioni comparabili e con
successo, registrando anche durata e lunghezza. Il colore di un telo da solo
non dimostra che sul robot reale quel terreno consumi più energia.

## 12. Problemi frequenti

| Messaggio / sintomo | Cosa controllare |
|---|---|
| `No module named rclpy` | `source scripts/activate.sh`, Python 3.10 e setup dei workspace |
| Nessun topic Spot/ZED | driver avviati, stesso ROS_DOMAIN_ID, rete, USB; `bash scripts/discover_ros.sh` |
| Nessun messaggio anche se il topic esiste | `ros2 topic info TOPIC --verbose`; QoS e nodo che pubblica davvero |
| `Configure ros.topics...` | completare wizard/YAML; i CHANGE_ME non sono nomi validi |
| Nessun topic comando compatibile | driver non attivo oppure usa un tipo custom: occorre un adapter specifico |
| Manca effort | verificare la configurazione/SDK del driver; non usare valori zero fittizi |
| `Odometry frame/child mismatch` | scegliere odom di body; correggere i frame, non i messaggi rinominandoli |
| Frame camera diverso o risoluzioni diverse | usare RGB rettificato, registered depth e CameraInfo della stessa camera |
| `Invalid intrinsics` / P traslata | usare CameraInfo della camera RGB/sinistra rettificata, non destra |
| `Stale/mismatched clock` | orologi/timestamp coerenti, dati recenti, niente use_sim_time; `date -Ins` |
| `No bracketing odometry` | odom più frequente, orologi coerenti; non usare una TF "latest" per nascondere l'errore |
| `Lookup/Connectivity/Extrapolation` TF | percorso TF completo e stamp corretto; verificare montaggio e orologi |
| `No new camera frame` | frequenza camera, pairing RGB/depth e carico GPU |
| `Motion disabled until...` | eseguire la verifica indicata, poi impostare il campo true nel YAML |
| `No subscriber` | topic comando errato o driver spento; verificare tipo e namespace |
| `Tilt guard` | movimento interrotto prudenzialmente; controllare robot e definizione dell'orientamento |
| Modello checksum diverso | ricopiare i modelli originali; non mescolare PCA/scaler fra profili |
| CUDA out of memory | chiudere altri processi GPU, `nvidia-smi`; non serve Isaac Sim sul PC reale |
| Inferenza lenta / command rejected | usare `--device cuda:0`, verificare `nvidia-smi`, chiudere carichi; mantenere il controllo vicino ai 5 Hz |
| Errore NumPy / estensioni compilate | assicurarsi che `.venv` usi numpy 1.26.4; non aggiornare il numpy di sistema |
| Errore transformers/torchvision | usare il venv dedicato e versioni compatibili; torchvision non è richiesto dal nostro codice |

Per controllare le versioni effettivamente caricate:

```bash
which python3
python3 -m pip check
python3 -c 'import sys, numpy, torch, transformers; print(sys.executable); print(numpy.__version__, torch.__version__, transformers.__version__)'
python3 scripts/check_offline.py --device cuda:0 --with-dino
```

Un PC lento può eseguire il check offline con `--device cpu`, ma una pipeline
troppo lenta viene rifiutata per il movimento. Non aumentare indiscriminatamente
timeout/scadenze per farla partire: un comando calcolato su dati vecchi è diverso
dal comportamento allenato. Registrare l'errore e risolvere il carico/calibrazione.

## Fonti per le interfacce

- ROS 2 Humble QoS: https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html
- Driver Spot ROS 2: https://github.com/rai-opensource/spot_ros2/tree/main/spot_driver
- Wrapper ZED ROS 2: https://github.com/stereolabs/zed-ros2-wrapper

Versioni diverse del wrapper ZED pubblicano topic con nomi diversi: per questo la
procedura usa i topic realmente presenti invece di codificarne uno presunto.
