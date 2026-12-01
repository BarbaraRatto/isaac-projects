# Spot e ZED2 — dati e piano di lavoro da casa

Sessione del 19 novembre 2026. Questo file raccoglie la configurazione osservata, le misure già fatte, i problemi riproducibili offline e i dati da acquisire alla prossima prova. Per la cronologia completa, vedi [il riepilogo della sessione](RIEPILOGO_2026-11-19.md).

## Quale frequenza serve per il problema dei 400 ms?

**La prima misura da fare è il ritardo di `/joint_states` durante lo stesso check che fallisce.** La frequenza dei giunti è già stata misurata: 37,7 Hz nel test simultaneo, cioè un messaggio ogni 26,5 ms in media. Questa misura descrive quanto spesso arrivano i campioni. Per capire perché il programma ha trovato un campione vecchio di 204 ms serve anche l'età dei timestamp e il massimo intervallo fra messaggi.

| Valore | Che cosa misura | Esito delle prove |
|---|---|---|
| **400 ms** · `command_ttl_s` | Durata massima di validità di un comando della policy, calcolata dall'inizio del ciclo. Il comando scade anche prima se scadono i dati utilizzati. | I check in sola lettura non hanno pubblicato velocità. Nessuno degli arresti osservati è stato causato da questo limite. |
| **350 ms** · `max_sensor_age_s` | Età massima dell'ultimo campione di odometria, RGB o depth. | In un check, l'ultimo campione di odometria risultava vecchio di **540 ms**. |
| **200 ms** · `max_joint_age_s` | Età massima dell'ultimo messaggio dei giunti. | Due check si sono fermati a **205 ms** e **204 ms**. |
| **200 ms** · `pose_bracket_max_s` | Intervallo massimo fra le due pose odometriche che racchiudono il timestamp del fotogramma. | È un controllo di interpolazione distinto dall'età dell'ultimo messaggio dei giunti. |
| **40 ms** · `camera.sync_slop_s` | Scarto ammesso fra i timestamp di una coppia RGB/depth. | Massimo osservato **33,6 ms** nel test simultaneo con Spot. |
| **350 ms** · `max_inference_s` | Durata massima di un ciclo di elaborazione prima che l'azione venga rifiutata. | Nessuna prova live della policy completata durante la sessione. |

La policy è configurata a **5 Hz** e la pubblicazione delle velocità, quando abilitata, a **20 Hz**. Sono frequenze del programma. Il driver Spot usa anche una propria durata per `/cmd_vel`: il file di launch del laboratorio consultato contiene `cmd_duration: 0.25` s. È un valore letto dal file di configurazione, da confermare sul nodo attivo e con la procedura del laboratorio prima del movimento.

Nel codice, [`RobotIO.fresh()` e `snapshot()`](src/spot_real/ros_io.py#L140) confrontano l'ora ROS con i timestamp dei campioni. [`CommandGate`](src/spot_real/core.py#L103) applica la scadenza del comando e quella dei dati. I valori configurati sono in [hardware.yaml](config/hardware.yaml#L47).

## Topic da conservare

Questi sono tutti i topic necessari per riprodurre il check e analizzare i tempi. I topic delle camere interne di Spot, la point cloud ZED e l'odometria ZED sono stati visibili nelle liste, ma la pipeline usa i flussi qui sotto.

| Topic | Tipo | Uso e misure |
|---|---|---|
| `/zed/zed_node/rgb/color/rect/image` | `sensor_msgs/msg/Image` | RGB rettificata, 1280×720, `bgra8`. **29,6 Hz** nel test simultaneo. |
| `/zed/zed_node/depth/depth_registered` | `sensor_msgs/msg/Image` | Depth registrata sulla RGB, 1280×720, `32FC1` in metri. **29,6 Hz** nel test simultaneo. |
| `/zed/zed_node/rgb/color/rect/camera_info` | `sensor_msgs/msg/CameraInfo` | Matrice di proiezione `P` per la RGB rettificata. **30,0 Hz** nel test simultaneo. |
| `/odometry` | `nav_msgs/msg/Odometry` | Posa e velocità di Spot, `frame_id=odom`, `child_frame_id=body`. **37,7 Hz** nel test simultaneo, **48,3 Hz** nella misura separata. |
| `/joint_states` | `sensor_msgs/msg/JointState` | Nomi dei 12 giunti, posizione, velocità ed effort. **37,7 Hz** nel test simultaneo e circa **41–42 Hz** nelle misure separate precedenti. Nomi esatti nel [file hardware](config/hardware.yaml#L30). |
| `/tf` | `tf2_msgs/msg/TFMessage` | Trasformazioni dinamiche, tra cui `odom → body`. Frequenza e ritardo di questo tratto da misurare direttamente. |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | Trasformazioni fisse. Serve la TF reale `body → zed_camera_link` e la TF interna ZED `zed_camera_link → zed_left_camera_frame_optical`. |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | Uscita della pipeline in modalità movimento. Visto un subscriber `/spot_ros2`, QoS reliable, e zero publisher durante il controllo. Escluderlo dal rosbag diagnostico. |

RGB, depth e CameraInfo hanno lo stesso frame, `zed_left_camera_frame_optical`. In 15 secondi sono arrivati **445 RGB, 445 depth, 451 CameraInfo, 566 odometrie e 566 messaggi dei giunti**. Sono state abbinate **443 coppie RGB/depth**, cioè **29,5 Hz**.

Nella misura separata dell'odometria, la pausa massima tra arrivi è stata **57 ms**. L'età dei messaggi all'arrivo era **18 ms in media**, **52 ms al massimo**. Il picco di 540 ms è stato osservato durante il check, in un altro intervallo. Per `/joint_states` abbiamo già misurato le frequenze. **Manca la misura del ritardo dei timestamp durante il check**. Per `odom → body` è stato osservato un fotogramma circa **33,2 ms** più recente dell'ultima TF disponibile, ma manca una serie temporale del ritardo TF.

## Log e materiale da portare a casa

Porta la cartella **con i pesi in `models/`**. Include profili, pesi actor, PCA, scaler, riferimenti numerici e DINO. Un semplice clone può escludere i file `.pt` perché sono ignorati da Git. Porta anche `config/`, `src/`, `scripts/`, `tests/`, questo file e l'intera cartella `results/`. L'archivio prodotto da `scripts/package.sh` include i pesi ed esclude il contenuto di `results/`, quindi i risultati vanno copiati a parte se usi quello script. Il `.venv` si ricrea sul PC di casa. Per questa analisi bastano gli estratti dei topic e dei log del driver, senza credenziali né configurazioni Wi‑Fi.

| Prova salvata | Risultato |
|---|---|
| [17:21 · log giunti](results/20261119_172100_339664_test12_inputs/errors.log) | Età 205 ms, oltre il limite di 200 ms. |
| [17:26 · log odometria](results/20261119_172623_638501_test12_inputs/errors.log) | Età 540 ms, oltre il limite di 350 ms. |
| [18:05 · log TF](results/20261119_180529_718514_test12_inputs/errors.log) | Fotogramma 33,2 ms più recente dell'ultima TF dinamica disponibile. |
| [18:15 · ultimo log](results/20261119_181534_366024_test12_inputs/errors.log) | Dopo tre `INPUTS OK`, il check si è fermato sui giunti a 204 ms. |

Ogni cartella risultati contiene la configurazione effettiva in `config.json` e i log disponibili. **Nelle cartelle attuali non ci sono rosbag, `rgbd.npz` o sequenze di messaggi grezzi.** Le misure storiche sopra sono salvate qui come riepilogo. I topic live non erano visibili al momento della preparazione di questo file, quindi una registrazione richiede la prossima connessione ai driver. La TF statica a zero ha verificato il collegamento degli alberi. Le misure reali del montaggio rimangono da acquisire.

## Che cosa puoi fare a casa

Con l'ambiente Python del progetto pronto puoi verificare modelli, inferenza, interpolazione delle pose e scadenza dei comandi senza Spot o ZED. Su una macchina senza GPU usa `cpu`. Gli script di setup del progetto si aspettano Ubuntu 22.04, Python 3.10 e ROS 2 Humble. Lo script di verifica dei modelli può girare senza ROS se hai già installato le dipendenze Python.

```bash
cd ~/spot_real_navigation
source scripts/activate.sh
python3 scripts/check_offline.py --device cpu --with-dino
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q
```

Per il problema dei tempi, puoi partire da [test_core.py](tests/test_core.py), che prova già la scadenza dei comandi, l'interpolazione e i gap dei giunti. A casa puoi simulare un flusso interrotto, messaggi frequenti ma con timestamp vecchi e una TF che arriva dopo la foto. Sono scenari distinti e i log live servono per capire quale si verifica sul robot. Con i dati salvati attualmente puoi analizzare il codice e simulare questi casi. Una riproduzione fedele richiede i messaggi della sessione e i loro timestamp di acquisizione e di registrazione.

## Dati da raccogliere alla prossima sessione

### Prima la diagnosi più leggera

Con entrambi i driver e la TF del montaggio attivi, a Spot fermo, avvia i due comandi qui sotto in **due terminali separati**, poi avvia il check in un terzo. Scegli lo stesso Wi‑Fi prima di avviare i driver.

```bash
# Terminale A
timeout 45s ros2 topic delay /joint_states 2>&1 | tee ~/spot_joint_delay.txt
```

```bash
# Terminale B
timeout 45s ros2 topic hz /joint_states 2>&1 | tee ~/spot_joint_hz.txt
```

```bash
# Terminale C, nel progetto, con il venv e il workspace ROS caricati
python3 run_real.py --config config/hardware.yaml \
  --profile test12 --check-inputs --seconds 10
```

Salva i due file e la cartella indicata da `RESULTS:`. Se torna l'errore di odometria, ripeti sostituendo `/joint_states` con `/odometry` nei monitor. Se torna l'errore di estrapolazione della TF, salva anche l'output di `timeout 20s ros2 run tf2_ros tf2_monitor odom body`. Per l'inventario completo dei topic e dei tipi usa `ros2 topic list -t > ~/spot_zed_topics.txt` con entrambi i driver accesi.

- **Gap alto in `hz`**: durante la misura c'è stata una pausa nella ricezione dei messaggi.
- **Gap basso e `delay` alto**: i messaggi arrivano regolarmente ma con timestamp vecchi. Da distinguere ritardo a monte e differenza di orologio.
- **Entrambi bassi mentre il check fallisce**: confrontare nello stesso intervallo il campione visto dal monitor e l'ultimo campione elaborato dalla pipeline. Questo aiuta a individuare ritardi nel processo, senza aumentare alla cieca i limiti di età o il watchdog.

### Se serve riprodurre il problema con dati reali

Registra prima una prova breve. Le due immagini grezze a 1280×720 occupano complessivamente circa **220 MB/s a 30 Hz**, quindi 12 secondi richiedono un ordine di grandezza di **2–3 GB**. Il registratore può incidere sul carico del PC. Usa la misura leggera qui sopra come confronto.

```bash
cd ~/spot_real_navigation
source /opt/ros/humble/setup.bash
source ~/ros_ws/install/setup.bash
spot_bag="results/spot_zed_$(date +%Y%m%d_%H%M%S)"
timeout --signal=INT 12s ros2 bag record -o "$spot_bag" \
  /odometry /joint_states /tf /tf_static \
  /zed/zed_node/rgb/color/rect/image \
  /zed/zed_node/depth/depth_registered \
  /zed/zed_node/rgb/color/rect/camera_info
ros2 bag info "$spot_bag"
```

Controlla che il bag contenga messaggi per tutti e sette i topic, incluso `/tf_static`, e porta a casa **l'intera cartella del bag**. Annota insieme al bag posizione e orientamento misurati della camera e il comando pubblico usato per la TF di montaggio.

A casa puoi ispezionare e riprodurre il bag su un grafo ROS isolato, senza collegamento a Spot. Per usare `run_real.py` direttamente in replay occorre che il nodo legga il tempo registrato tramite `/clock` e `use_sim_time`. L'entrypoint attuale inizializza ROS con `rclpy.init(args=[])`, quindi il passaggio dei parametri ROS da riga di comando richiede una piccola modifica. Un semplice replay con l'orologio reale farebbe sembrare vecchi i timestamp registrati. Anche con il tempo simulato, il replay serve a studiare i dati e la sequenza dei ritardi. L'emissione reale delle velocità e l'arresto del driver vanno verificati sul robot, secondo la [guida del laboratorio](docs/COMANDI_PC_REALE.md).
