# Dati e comportamento del runtime

## Percorso dei dati

ZED USB → wrapper ROS 2 → RGB rettificato + depth allineata + CameraInfo → DINOv2
congelato → PCA del profilo → memoria nel frame odom → query 9×9 robocentrica.
Spot driver → odometria + JointState + TF → stato del robot e energia.
Questi due rami costruiscono 3255 input grezzi; l'actor applica gli scaler salvati
e restituisce due azioni. Il runtime le converte in velocità e le passa al driver.
Il controllore Boston Dynamics muove le zampe; quello di Isaac non viene usato.

La policy non riceve una mappa globale, etichette dei terreni, attrito o dati del critic.
Il goal può essere espresso in odom senza conoscere in anticipo la mappa.

## Input ROS implementati

| Dato | Tipo | Contratto |
|---|---|---|
| RGB | `sensor_msgs/msg/Image` | rgb8/bgr8/rgba8/bgra8, rettificato, non compresso |
| Depth | `sensor_msgs/msg/Image` | 32FC1 in metri o 16UC1 con scala dichiarata; distanza Z ottica, non radiale |
| Calibrazione | `sensor_msgs/msg/CameraInfo` | stessa camera, risoluzione e frame ottico; P per il rettificato sinistro |
| Stato | `nav_msgs/msg/Odometry` | posa body in odom, twist di body nel frame body |
| Giunti | `sensor_msgs/msg/JointState` | 12 giunti zampe, velocity rad/s ed effort = coppia Nm, timestamp valido |
| Trasformazioni | TF / TF statiche | odom verso camera optical e link da filtrare, all'istante dell'immagine |
| Uscita | `geometry_msgs/msg/Twist` o `TwistStamped` | vx avanti in m/s, wz sinistra in rad/s, espresse nel body |

Altri tipi di messaggio richiedono un adapter, non basta cambiarne il nome nel YAML.
Se manca la coppia nei JointState bisogna esporla dai dati del driver/SDK: non
stimarla come zero e non sostituirla con corrente senza un modello verificato.
La posizione dei giunti non entra nell'actor. Il filtro dei ritorni sul robot usa
le posizioni dei link già pubblicate in TF (dunque il driver deve fornire la cinematica).

I dati devono usare orologi coerenti. Le immagini sono accoppiate per timestamp;
la posa del corpo alla cattura è interpolata fra odometrie. La proiezione usa TF
alla cattura, non l'ultima posa disponibile. La query della griglia e lo stato
usano invece la posa recente, con controllo dell'età. Non c'è estrapolazione.

## I 15 input di stato, nell'ordine del training

| Indici | Contenuto | Unità / frame / scaler |
|---|---|---|
| 0–1 | goal relativo XY | yaw di body, metri, diviso per 10, senza centratura |
| 2–4 | velocità lineare XYZ | frame body completo, m/s, scaler salvato |
| 5–7 | velocità angolare XYZ | frame body completo, rad/s, scaler salvato |
| 8–10 | gravità proiettata | vettore unitario body, tipicamente [0,0,-1], nessuno scaler |
| 11–12 | azione precedente | normalizzata nelle unità del training; riflette il comando limitato |
| 13 | potenza meccanica media mobile | W, costante di tempo 1 s, scaler salvato |
| 14 | frazione di tempo residuo | [0,1], nessuno scaler |

L'odometria deve descrivere il corpo di Spot, non la camera o una proiezione a
terra come `base_footprint`. L'altezza del corpo serve alla geometria relativa.
Se il twist è espresso in un frame differente, va trasformato correttamente
(incluso il cambio di punto se il frame ha un'origine diversa); non rinominare il frame.
Quaternioni ROS xyzw vengono convertiti nell'ordine interno wxyz.

## Le 81 celle: 40 elementi ciascuna

Query nel frame traslato sulla base e ruotato solo dello yaw, x avanti, y sinistra,
z verticale. Centri da −2 a +2 metri ogni 0.5 m su entrambi gli assi. Ordine
`ix*9+iy`: x esterno, y interno. L'area coperta dalle celle arriva a ±2.25 m.

Per cella: PCA32, altezza media relativa, slope_x, slope_y, rugosità, visual_valid,
geometry_valid, visual_age, geometry_age. Le due pendenze sono angoli in radianti.
La griglia non osservata ha validità 0; non viene riempita con terreno inventato.
La memoria conserva osservazioni in bin XY da 10 cm nel frame odom e le raggruppa
nuovamente in celle alla query. Le età vengono saturate a 90 s; come nel training,
un bin vecchio non viene automaticamente cancellato. Ogni avvio azzera la memoria.

DINO: RGB uint8, resize OpenCV LINEAR a 518×518 senza crop, rescale /255 e
normalizzazione ImageNet del processor originale. 37×37 patch, 384 elementi;
PCA384→32 prima della proiezione. I pesi sono locali. CPU per memoria/geometria
e preprocessing; DINO/PCA/actor sul device scelto. Nessuna simulazione.

## Energia e tempo

Potenza = Σ|τᵢ q̇ᵢ| sui 12 giunti. Integrazione trapezoidale a ogni JointState;
nessuna integrazione su buchi di dati. Lavoro meccanico assoluto, non consumo
elettrico della batteria. L'EMA usa energia/durata dell'intervallo di controllo
con beta=exp(−dt/1s). Comprende l'allineamento iniziale. Il campionamento reale
può differire dai 200 Hz del simulatore: registrare la frequenza e il significato
fisico dell'effort prima di confrontare valori assoluti di joule.

Raggio goal 0.55 m. Deadline clip(15+4×distanza iniziale, 30, 90) secondi,
comprensiva dell'allineamento. Allineamento iniziale algoritmico: errore ≤10° per
3 tick, guadagno 1.5, massimo 0.8 rad/s e 12 s, ulteriormente limitato dal YAML.
Non impedisce alla policy di girare durante la navigazione.

Azioni normalizzate: vx=(a0+1)×0.8; wz=a1×1.5; vy=0.
**Azione [0,0] significa vx=0.8 m/s. Lo stop viene inviato come velocità fisica zero.**
I limiti iniziali 0.4 m/s e 0.5 rad/s riducono il comando e possono cambiare il
comportamento rispetto alla simulazione: comando proposto, limitato e pubblicato
sono salvati separatamente.

## Cosa resta da verificare sul posto

Topic, tipi, frame, unità, orologi, coppie effettivamente disponibili, TF camera
misurata, filtro sui link, accettazione dei comandi e timeout del driver. Il
programma non chiama automaticamente claim/lease, power_on, stand o servizi
E-stop. La procedura del driver già usato in laboratorio deve essere seguita.
L'arresto interno copre dati vecchi/inferenza lenta; il timeout del driver deve
coprire anche crash del processo, rete e computer spento.

Il test12 simulava resistenza orizzontale sul verde e il test13 attrito da ghiaccio
sul nero. Un telo colorato reale non riproduce automaticamente queste proprietà.
Scegliere il colore appreso non dimostra da solo un risparmio energetico reale.
