# Spot e ZED2 — 23 novembre 2026

La pipeline con ROS 2 Humble riceve i dati di Spot e della ZED2. L'ultimo controllo degli ingressi di `test13` è passato per 10 secondi. Il dry run successivo ha calcolato proposte di velocità su GPU, poi si è fermato perché a un ciclo mancava una nuova coppia RGB/depth. Entrambe le prove erano in sola lettura e l'esito del movimento reale resta da verificare.

## Configurazione salvata a fine giornata

| Impostazione | Prima | Ora | Dove |
|---|---:|---:|---|
| Età massima di odometria, RGB e depth | 500 ms | 1 s | `timing.max_sensor_age_s` |
| Validità massima del comando | 500 ms | 1 s | `timing.command_ttl_s` |
| Scarto ammesso per associare RGB e depth | 40 ms | 80 ms | `camera.sync_slop_s` |
| Età massima dei dati dei giunti | 200 ms | 400 ms | `timing.max_joint_age_s` |

I quattro valori sono identici in [hardware.yaml](config/hardware.yaml) e [hardware_bench.yaml](config/hardware_bench.yaml), per entrambi i profili `test12` e `test13`. Durante la giornata era stata aggiunta una soglia separata per le immagini, poi rimossa dai due YAML su richiesta. Il codice mantiene la lettura opzionale di quella voce, quindi con gli YAML attuali le immagini seguono `max_sensor_age_s`. Il validatore in [settings.py](src/spot_real/settings.py) ora accetta TTL fino a 1 s. La scadenza del comando può essere anticipata dalla scadenza degli ingressi effettivamente usati.

La policy gira a 5 Hz e il publisher dei comandi è configurato a 20 Hz quando è abilitato il movimento. `pose_bracket_max_s` è 200 ms e `max_inference_s` è 350 ms. Il termine di 30 s del dry run è separato dal timeout di avvio e dal watchdog.

La ZED2 è in HD720 (1280×720), con acquisizione SDK a 30 Hz e pubblicazione RGB/depth a **15 Hz**. Il valore di pubblicazione è stato impostato nel file del driver `~/ros_ws/src/zed-ros2-wrapper/zed_wrapper/config/zed2.yaml`, a cui punta anche il file installato. Per riprodurlo su un altro PC si può applicare [config/zed.yaml](config/zed.yaml) tramite [scripts/launch_zed.sh](scripts/launch_zed.sh). Anche [config/zed_bench.yaml](config/zed_bench.yaml), preparato inizialmente a 5 Hz, è stato riportato a 15 Hz. L'ultimo controllo sul nodo ha restituito `Double value is: 15.0`.

Lo script passa `publish_tf:=false`, `publish_map_tf:=false` ed `enable_ipc:=false`. Il launch diretto usato a fine giornata passa i due flag TF e carica i 15 Hz da `zed2.yaml`. Per ripetere una prova esplicitamente con IPC disabilitato, aggiungere `enable_ipc:=false` al comando diretto. Durante un riavvio sono comparse due istanze ZED nel grafo ROS e la richiesta del parametro è andata in timeout. È stata fermata l'istanza residua e poi la ZED è stata rilanciata una sola volta.

## Modifiche al codice e diagnosi temporale

- In [runner.py](src/spot_real/runner.py) è stato aggiunto l'import di `sys` per riportare correttamente gli errori. Prima un `NameError` nel gestore poteva sovrapporsi alla causa iniziale.
- In [ros_io.py](src/spot_real/ros_io.py) la conversione delle immagini avviene fuori dal lock dello stato e le callback immagini usano un gruppo dedicato. Questo limita il tempo in cui la conversione può bloccare l'aggiornamento di odometria e giunti.
- Il lookup TF usa il timestamp dell'immagine ricostruito come intero da secondi e nanosecondi. In sola lettura può attendere fino a 100 ms la TF richiesta, mentre con movimento abilitato usa 30 ms. L'interpolazione della posa cerca due campioni di odometria che racchiudano l'istante dell'immagine ed è un controllo distinto dal lookup TF.
- La catena geometrica richiesta è `odom → body → zed_camera_link → zed_left_camera_frame_optical`. Il primo tratto si aggiorna con Spot. La TF del montaggio e i collegamenti interni della camera sono fissi. In una misura le TF interne avevano posa costante ma venivano emesse anche su `/tf`, con ritardi d'arrivo molto variabili rispetto all'immagine. Una prova con IPC disabilitato ha mostrato un flusso più regolare. Il miglioramento osservato è associato alla configurazione della prova, senza una misura isolata che attribuisca ogni ritardo all'IPC. [Misura TF](results/20261123_130005_559356023_zed_internal_tf/summary.txt) · [Prova IPC disabilitato](results/20261123_130237_691235505_zed_ipc_disabled/image_timing.log)

## Prove e risultati

| Prova | Risultato osservato |
|---|---|
| Prime prove di mattina | Il controllo degli ingressi si interrompeva per campioni oltre le soglie. Un dry run di `test12` ha trovato la TF più recente circa 92 ms prima dell'istante richiesto. In una misura separata, i giunti avevano ritardo medio 8–9 ms e picco 95 ms. |
| Confronto iniziale della pubblicazione a 15 Hz | Con il flusso già irregolare, sia il riferimento sia la prova ricevevano circa 5,5 coppie/s, con pause di 363–382 ms. In quelle finestre la mediana acquisizione→pubblicazione dell'RGB era 334–343 ms. |
| VGA temporanea e ritorno a HD720 | In VGA sono state misurate 29,8 coppie/s e pause fino a 66 ms. Dopo il ripristino di HD720 una finestra ha raggiunto 29,6 coppie/s e un'altra si è fermata a 12,8 coppie/s. È rimasta HD720. Il confronto include riavvii del driver e la variabilità si è vista anche a risoluzione uguale. |
| Test di `test12` a circa 30 e 15 Hz | Entrambi i dry run del confronto hanno completato 30 s con 150 immagini usate e zero comandi pubblicati. A 15 Hz le coppie erano 14,79/s, con pausa massima 137,2 ms. Nel riferimento erano 29,63/s, con pausa massima 74,7 ms. |
| Tre dry run successivi con tolleranza di 40 ms | Due stop per assenza di una nuova coppia, uno per TF in ritardo di circa 133 ms rispetto alla foto. In un caso la prima coppia osservata dopo lo stop è arrivata circa 4 ms più tardi. Le coppie osservate avevano scarto entro 33,6 ms. |
| Verifiche automatiche e offline | 15 test Python passati. Il controllo offline CUDA con DINO ha verificato entrambi i profili. |
| Ultimo `--check-inputs` di `test13` | `inputs_passed`, circa 10,6 s di durata, movimento disabilitato. |
| Ultimo dry run di `test13` | Goal iniziale a 1 m davanti a Spot. La policy ha proposto più volte `vx=0.4 m/s`, `wz=-0.5 rad/s`, con pipeline tra 54 e 66 ms nelle righe di navigazione mostrate. Stop per `No new camera frame at the navigation tick`. Il run è durato circa 10,4 s totali, incluso l'avvio. |

Fonti dei confronti di giornata. [Prima misura a 15 Hz](results/20261123_123522_730311689_zed_15hz_comparison) · [VGA e HD720](results/20261123_124134_518469800_zed_vga_comparison) · [Confronto dry run 30/15 Hz](results/20261123_153357_354127519_dryrun_zed_15hz/confronto.txt) · [Tre dry run a 40 ms](results/20261123_154907_234507314_zed_sync40/dryrun_comparison.txt) · [Ingressi test13](results/20261123_183031_699254_test13_inputs/summary.json) · [Dry run test13](results/20261123_183229_420806_test13_dryrun/summary.json)

## Situazione attuale e prossima verifica

Lo stop di `test13` significa che al tick di navigazione la pipeline aveva ancora il timestamp della coppia già usata. A 5 Hz i tick distano circa 200 ms. La soglia di 1 s riguarda l'età dei dati, mentre gli 80 ms riguardano la distanza tra i timestamp RGB e depth. Anche una coppia entro entrambe le soglie può essere la stessa del tick precedente.

Dopo il dry run, `ros2 topic hz` ha osservato sull'RGB un intervallo massimo di **1,495 s** durante la partenza della misura. La media complessiva è salita fino a **11,2 Hz**, con molte finestre finali vicine a 15 messaggi al secondo. Sul depth la media finale era **14,5 Hz** con intervallo massimo di **151 ms**. Le misure sono state fatte in sequenza e separatamente dal dry run. Una pausa RGB di quella durata spiegherebbe lo stop se capitasse durante il run, ma la causa del singolo stop resta da misurare.

La prossima verifica è registrare nello stesso dry run di `test13` l'arrivo di RGB, depth e delle coppie accettate dalla pipeline. Vicino allo stop confrontare il timestamp dell'ultima coppia usata, lo scarto RGB/depth e gli intervalli di arrivo. Si può così distinguere un buco in uno stream, una coppia arrivata dopo il tick o un mancato abbinamento. Se ricompare uno stop TF, confrontare separatamente il timestamp della foto con quello dell'ultima TF e con i due campioni di odometria.

Il file hardware ha ancora i flag di verifica del movimento a `false` e la lista `self_filter_frames` vuota. Il controllo degli ingressi attesta il flusso dei dati. Calibrazione del montaggio, correttezza geometrica e movimento reale restano da verificare.
