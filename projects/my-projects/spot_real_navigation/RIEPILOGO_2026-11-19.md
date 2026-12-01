# Spot e ZED2 — riepilogo del 19 novembre 2026

## Ambiente e policy

- Ubuntu con ROS 2 Humble. I driver usano il Python di sistema e il workspace `~/ros_ws`. Il terminale della pipeline usa il `.venv` tramite `source scripts/activate.sh`.
- PyTorch 2.7.0+cu128 con CUDA disponibile. Verifiche offline CPU e GPU con DINO superate per test12 e test13. Tutti i 14 test automatici passano con `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, che evita il caricamento di un plugin ROS che richiede `lark`.

## ZED2 e rete

- Collegamento diretto USB 3 a 5000 Mbit/s. Con la prolunga Ugreen da 3 m, la camera è stata rilevata via USB a 480 Mbit/s, ma il driver ha restituito `CAMERA NOT DETECTED` su più tentativi. La causa della perdita del collegamento USB 3 resta da determinare.
- Verificati RGB rettificata, depth registrata e CameraInfo a 1280×720 nel frame `zed_left_camera_frame_optical`. Controllo visivo dell’allineamento fatto in RViz. Il messaggio `Stereo is NOT SUPPORTED` riguarda la visualizzazione stereoscopica di RViz.
- Dopo il passaggio tra Wi‑Fi di Spot e Wi‑Fi del laboratorio, i topic ZED sono spariti anche con il processo ancora attivo. Il riavvio della sola ZED sulla nuova rete li ha ripristinati. Il rilevamento dei nodi ROS tramite DDS è la spiegazione probabile. Nelle prossime prove conviene scegliere la rete prima di avviare i driver.
- In un tentativo di avvio, la ZED ha restituito `NO GPU DETECTED` e CUDA 999. Il kernel registrava Xid 31 e Xid 154 con richiesta di riavvio del PC. La ZED ha poi ripreso a pubblicare.

## Comunicazione con Spot

- Il percorso del launch nel README del workspace è stato adattato al PC. Il file è `~/ros_ws/src/spot_ros2/spot_driver/config/spot_ros_example.yaml`. I suoi automatismi possono accendere i motori e far alzare Spot all’avvio. Per avvio, arresto e passaggio di rete seguire la procedura del laboratorio.
- Confermati `/odometry` con frame `odom` e `body`, `/joint_states` con 12 giunti e campi `velocity` ed `effort`, e `/cmd_vel` di tipo `geometry_msgs/msg/Twist` con subscriber `/spot_ros2`.
- Con entrambi i driver attivi, il test da banco simultaneo di 15 s ha ricevuto 445 frame RGB, 445 depth, 451 CameraInfo e 566 messaggi ciascuno di odometria e giunti. Abbinate 443 coppie RGB/depth, pari a 29,5 Hz, con scarto massimo di 33,6 ms entro la tolleranza di 40 ms.
- Nella misura separata, l’odometria è arrivata a circa 48 Hz, con intervallo massimo di 57 ms e ritardo medio di 18 ms (massimo 52 ms).

## Montaggio e controlli della pipeline

- Preparata una configurazione da scrivania e provata una TF approssimata a robot fermo. Poi la ZED è stata montata su Spot ed è stato ripreso il controllo con `config/hardware.yaml`.
- Inizialmente Spot e ZED erano in due alberi TF separati. Una TF statica provvisoria a zero da `body` a `zed_camera_link` ha collegato gli alberi. Per validare la proiezione serve sostituirla con posizione e orientamento del montaggio misurati.
- I check hanno rilevato, in tentativi diversi, un campione di odometria di 540 ms (limite 350 ms), una TF dinamica ferma a un timestamp 33 ms precedente al fotogramma e ritardi intermittenti dei giunti. Nell’ultimo check sono comparsi tre `INPUTS OK`, poi il controllo si è fermato su un messaggio dei giunti vecchio di 204 ms (limite 200 ms). Il log misura l’età del campione e lascia aperta la causa. [Ultimo log](results/20261119_181534_366024_test12_inputs/errors.log)
- La prova live della policy e il movimento comandato dalla policy restano da eseguire.

## File modificati

- [config/hardware.yaml](config/hardware.yaml) — topic ZED e Spot, frame e nomi dei 12 giunti.
- [config/hardware_bench.yaml](config/hardware_bench.yaml) — configurazione separata per prove da scrivania a robot fermo.
- [src/spot_real/runner.py](src/spot_real/runner.py) — aggiunto `import sys` per stampare correttamente gli errori.
- [src/spot_real/ros_io.py](src/spot_real/ros_io.py) — attesa TF da 30 a 100 ms per check e dry run, sempre al timestamp del fotogramma. I limiti di età degli input sono rimasti quelli precedenti.

## Prossima sessione

1. Misurare e pubblicare la TF reale del montaggio. Con entrambi i driver avviati, verificare la catena con `tf2_echo body zed_left_camera_frame_optical`.
2. Ripetere a Spot fermo `python3 run_real.py --config config/hardware.yaml --profile test12 --check-inputs --seconds 10`. Se l’errore sui giunti si ripete, misurare frequenza e ritardo di `/joint_states` durante il check.
3. Dopo `FINISHED: inputs_passed`, controllare la proiezione RGB/depth e fare il dry run. Prima del movimento, completare il filtro di corpo e zampe e verificare unità, timeout del driver e arresto secondo la [guida per il PC reale](docs/COMANDI_PC_REALE.md).
