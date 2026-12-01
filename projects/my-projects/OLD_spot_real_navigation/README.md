# Spot reale — test12 e test13 SAC Re

Cartella autonoma per Ubuntu 22.04, Python 3.10 e ROS 2 Humble. Nessun Isaac Sim,
Nav2 o cartella di training necessari. Codice e modelli sono qui; ROS e i driver
devono già essere disponibili sul PC degli esperimenti.

**Iniziare da [docs/COMANDI_PC_REALE.md](docs/COMANDI_PC_REALE.md)**: contiene la
procedura completa, i comandi da copiare, la configurazione e i problemi comuni.
Non occorre avere accesso alla chat. [docs/CONTRATTO_INPUT.md](docs/CONTRATTO_INPUT.md)
descrive tutti i dati, i frame e i limiti del trasferimento dalla simulazione.

Due profili condividono il codice e DINOv2, mantenendo PCA e scaler propri:

| Profilo | Modello di riferimento | Transizioni |
|---|---|---:|
| `test12` | `policy_best.pt`, eval `new_map_eval_01_20261113_004658_779030` | 912178 |
| `test13` | `policy_best.pt`, eval `new_map_eval_01_20261113_005856_846789` | 1142939 |

I file `models/*/manifest.json` riportano origine, SHA256 e firma del training.
L'actor è stato esportato dal checkpoint selezionato; non da `actor.pt` della run
che potrebbe rappresentare un modello diverso. Non servono replay, critic o optimizer.
PCA e scaler sono congelati, non vengono aggiornati durante gli esperimenti.

## Uso, dopo la configurazione

```bash
source scripts/activate.sh
python3 run_real.py --profile test12 --goal-forward 2 --goal-left 0
python3 run_real.py --profile test13 --goal-odom 4 2
```

Questi due comandi sono **senza movimento**. L'opzione `--enable-motion` abilita
esplicitamente la pubblicazione delle velocità solo dopo i controlli della guida.
Il goal relativo diventa un punto fisso al momento dell'avvio della missione;
`--goal-odom X Y` è già un punto fisso. Non è implementato il clic su una mappa.

Le cartelle `results/<data>_<profilo>_<modalità>/` contengono configurazione,
traiettoria, energia, comandi realmente pubblicati, esito ed errori. Per i grafici:

```bash
python3 scripts/plot_results.py results/NOME_CARTELLA
```

## Trasferimento

L'archivio `spot_real_navigation.tar.gz` contiene questa cartella, inclusi modelli
e DINO, esclusi ambiente virtuale e risultati. Copiare sul PC reale ed estrarre.
Per ricrearlo: `bash scripts/package.sh`. Le dipendenze Python si installano sul
PC di destinazione con `bash scripts/setup_env.sh`; occorre Internet per questo
primo passaggio. L'inferenza successiva usa solo pesi locali.

Per trasferire tutto usare l'archivio o copiare la cartella completa: i pesi `.pt`
sono ignorati dal `.gitignore` generale del progetto e non arrivano con un semplice
clone di Git. L'archivio li include esplicitamente.

## Stato delle verifiche

Le verifiche offline coprono identità dei modelli, output dell'actor e DINO/PCA
rispetto al codice originale, coordinate, memoria visiva, conversioni immagini,
energia e arresto per scadenza dei comandi. I test su camera e robot reali devono
ancora essere svolti: i nomi dei topic, i frame, il montaggio e le coppie disponibili
non possono essere confermati senza quel PC.
