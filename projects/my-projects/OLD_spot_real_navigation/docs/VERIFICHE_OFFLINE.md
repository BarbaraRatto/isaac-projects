# Verifiche eseguite prima del trasferimento

Preparazione: 18 novembre 2026. Nessun driver avviato, nessuna simulazione o
comunicazione con Spot. Queste verifiche non sostituiscono le prove sul PC reale.

- Identità SHA256 dei due `policy_best.pt` confrontata con i metadati degli
  esperimenti `new_map_eval_01` del 13 novembre.
- Esportazione diretta di actor/scaler dal checkpoint e PCA incorporata nello
  stesso checkpoint; DINO originale condiviso, verificato per checksum.
- Per ciascun profilo, confronto con il codice originale su 32 osservazioni con
  diversi goal, stati e maschere: errore massimo all'esportazione **0**.
- Stesso actor caricato anche con PyTorch 2.7.0 CPU: differenze numeriche massime
  circa 3.6e-7 e 1.5e-7, entro la tolleranza del check portabile.
- DINO/PCA su un'immagine riproducibile confrontato con l'estrattore originale:
  errore massimo **0** per entrambi i profili (CPU, transformers 5.8.1,
  torchvision 0.22.0). Il riferimento è incluso per ripetere il check sul nuovo PC.
- **14 test passati**: goal fisso e cambi di orientamento, gravità, comandi e stop,
  watchdog, energia a timestamp, interpolazione pose, immagini con padding e
  endianness, memoria robocentrica, blocco del movimento con configurazione
  incompleta, inferenza congelata e conversione dei messaggi ROS reali in memoria.
- Import dell'adapter con ROS 2 Humble/Python 3.10 verificato. I test dei messaggi
  non creano nodi né pubblicano sul robot.
- Grafici PDF/PNG e tabella verificati su dati sintetici, separati dai risultati
  sperimentali. Verificata sintassi Python e shell.

Da svolgere sul PC degli esperimenti: installazione del venv su quel sistema,
check GPU, topic/frame/tempi, montaggio camera e proiezione del pavimento, filtro
ritorni del robot, disponibilità e unità delle coppie, ricezione dei comandi e
timeout del driver. La configurazione di esempio lascia il movimento bloccato
finché queste verifiche non sono state eseguite.
