# Revisione della tesi inglese · commenti ZB

Il registro si riferisce a `main_ZB.pdf` (107 pagine). I numeri di pagina e di sezione si riferiscono alla copia annotata. Gli ID R001–R149 restano associati al passaggio originale anche se questo viene spostato. Il corpo del testo estratto dalla copia annotata coincide con quello della [versione originale](../thesis_eng/RoboticsLaTeX2/main.pdf). Le decisioni approvate sono applicate nella [versione corretta](RoboticsLaTeX2/main.pdf).

Le 149 annotazioni formano 143 discussioni. Sei sono risposte ad altre note. R103 è senza testo e la domanda compare nella sua risposta R104. Nelle tabelle, la colonna «Passaggio» identifica il contesto della nota. La colonna «Commento» riporta le parole del revisore. Le categorie sono una prima lettura del lavoro richiesto. Lo stato delle decisioni è riportato sotto, per ID.

## Ordine di lavoro proposto

1. **Concordare l’indice di metodologia, apprendimento ed esperimenti.** R001 riguarda l’ordine dei moduli, R066 propone un capitolo sul task RL e R116 chiede setup e risultati per ciascuna prova. Sono tre decisioni distinte. Per ciascuna conviene abbozzare l’indice prima di spostare i paragrafi.
2. **Chiarire i fatti che condizionano la riscrittura.** Tra questi rientrano l’origine dei segnali nella Fig. 3.7 (R050–R054) e l’uso di goal, odometria e marker in laboratorio (R115, R138–R139). Il sorgente documenta ciò che la tesi afferma. Per verificare cosa è avvenuto in laboratorio servono anche il protocollo, i log o la conferma dell’autrice.
3. **Rivedere un passaggio alla volta nella destinazione concordata.** Per lo stato dell’arte, concordare prima la fusione delle sottosezioni brevi (R012–R014), poi valutare definizioni, esempi e confronti. Aggiornare la presentazione dei capitoli in §1.5 dopo averne stabilito l’ordine.
4. **Chiudere le singole note.** Per una modifica concordata registrare il cambiamento e la sezione finale. Per una domanda registrare la risposta e il riscontro. Per un passaggio mantenuto registrare il motivo. Una fusione può risolvere più note, ciascuna conserva il suo ID.

## Risposte e decisioni

**Criterio concordato per la valutazione.** Per ogni proposta strutturale si verifica prima se bastano lo spostamento di blocchi interi, l’eventuale adeguamento dei titoli e poche frasi di raccordo. Le decisioni sul testo si prendono un commento alla volta.

**R001 · Accolta in parte e applicata.** Dopo la formulazione del problema, il §3.2.1 presenta il flusso delle informazioni e le frequenze. Seguono Spot, i sensori e l’ambiente simulato. Abbiamo tenuto i terreni alla fine del §3.2 perché l’esempio della resistenza sul terreno verde introduce il calcolo del lavoro ai giunti in §3.3. Abbiamo aggiornato le frasi che anticipano l’ordine dei contenuti in §1.5 e all’inizio del cap. 3. Il testo collega DINOv2 al blocco di percezione, identifica la potenza filtrata tra gli ingressi della policy e precisa che le frequenze si riferiscono alla simulazione. La figura d’insieme (ora Fig. 3.1) precede la spiegazione delle frequenze.

**R047 (seguito R048) · Accolta e applicata.** Il §3.2.2, *Simulated platform and sensors*, riunisce il modello di Spot, il controllore di locomozione e i sensori della piattaforma simulata. L’apertura del paragrafo sulla camera chiarisce a chi servono le osservazioni del terreno e collega la descrizione del controllore agli ingressi della policy di navigazione.

**R049 · Accolta e applicata.** Il §3.2.1 si intitola *Software modules*, come suggerito dal revisore. La descrizione del ciclo di navigazione e le frequenze di aggiornamento sono ora nella stessa sottosezione. Dopo la Fig. 3.1, il testo riprende dalla policy e indica con quale ritmo operano policy, controllore e simulatore.

**R050 · Accolta in parte e applicata.** Il §3.2.1 identifica *Perception + Spatial Memory* come il blocco della Fig. 3.1 in cui DINOv2 estrae le feature visive dall’immagine RGB. Le frequenze di policy, controllore e simulazione fisica sono presentate insieme subito sotto la figura per facilitarne il confronto.

**R051 · Già recepita con R049.** I paragrafi sulle frequenze e sulla sincronizzazione fanno ora parte del §3.2.1, *Software modules*, subito dopo la Fig. 3.1.

**R052 · Risolta.** Nella nuova Fig. 3.1 la camera RGB-D compare insieme a Spot. Il ramo di ritorno distingue i dati RGB-D forniti dalla camera dalla posa del robot.

**R053 · Risolta.** La cornice tratteggiata *Simulation* identifica il contesto simulato attorno al robot e alla camera. La freccia delle osservazioni parte dalla piattaforma. Il §3.2.3 descrive l’ambiente simulato e i terreni. Il §3.3 raccoglie il calcolo del costo energetico, utilizzato anche nelle prove sul robot reale.

**R054 · Risolta.** Il §3.3 distingue la potenza filtrata ricevuta dalla policy, il lavoro meccanico per intervallo usato nella penalità energetica e il lavoro totale accumulato nella missione. La Fig. 3.1 mostra i primi due percorsi con i blocchi *Filtered Joint Power* e *Mechanical Work*.

**R055 · Risolta.** Il titolo *Mechanical power at the joints* è stato rimosso. L’introduzione del §3.3 conduce direttamente alla definizione della potenza per giunto e all’equazione della potenza totale.

**R056 · Risolta.** Il calcolo del lavoro prosegue direttamente dalla definizione della potenza nel §3.3. Abbiamo tolto il titolo sull’integrazione temporale e adattato la frase di apertura. Le due equazioni documentano come si ottengono il lavoro per intervallo e il totale dell’episodio.

**R057 · Risolta.** Il §3.3 precisa che il conteggio inizia dopo l’impostazione della postura del robot. Abbiamo tolto da questo passaggio l’inciso sull’allineamento e il dettaglio sulla sua registrazione separata. Il §3.5.4 spiega quando Spot si orienta verso il goal e precisa che il lavoro di quella fase contribuisce al totale.

**R058 · Risolta.** Il §3.3 passa dal lavoro totale al feedback della policy con una frase che introduce la potenza media per intervallo. Abbiamo rimosso il titolo intermedio.

**R059 · Risolta.** Il reset indica l’inizio di un nuovo episodio. Il §3.3 precisa che in quel momento la potenza filtrata viene inizializzata a zero.

**R060 · Risolta.** Il §3.3 spiega che un giunto fermo sotto carico ha potenza meccanica nulla perché la sua velocità angolare è zero. Il motore può comunque assorbire corrente per mantenere la coppia richiesta.

**R061 · Risolta.** Il §3.4 passa dalla motivazione per combinare colore e profondità al paragrafo sull’acquisizione e la preparazione dei dati RGB-D. Il rimando al §3.2.1, *Software modules*, indica dove è descritta la sincronizzazione con la posa della camera.

**R062 · Risolta.** Abbiamo tolto il titolo su DINOv2 e PCA. La nuova frase di apertura riprende l’immagine RGB ridimensionata e introduce l’estrazione delle feature visive prima di descrivere i vettori delle patch e la riduzione con PCA.

**R063 · Risolta.** Il collegamento alla Fig. 3.8 ora atterra appena sopra l’immagine. La destinazione è stata verificata nel PDF ricompilato.

## Annotazioni per capitolo

### Indice

[Sorgente LaTeX](RoboticsLaTeX2/main.tex)

| ID | PDF / tesi | Passaggio | Prima lettura | Commento |
| --- | --- | --- | --- | --- |
| R001 | 6 / iv | Indice del cap. 3 · ordine di architettura, moduli e simulazione | Struttura | questo capitolo è un po' caotico. ti consiglio di tenere la problem formulation dove è, poi metti la system architecture modificata (quindi 3.2.4 e 3.2.5) che diventeranno 3.2 e poi per ogni blocco del grafico metti una sezione di spiegazioni di quel blocco. in fondo metti la spiegazione della simulazione, che a quel punto hai aggiunto anche nella system architecture. a parte l'organizzazione che farei così ci sono anche commenti singoli nelle varie parti |

### Capitolo 1 · Introduction

[Sorgente LaTeX](RoboticsLaTeX2/Chapter1/introduction.tex)

| ID | PDF / tesi | Passaggio | Prima lettura | Commento |
| --- | --- | --- | --- | --- |
| R002 | 13 / 2 | §1.1 · problema di navigazione e dettagli della soluzione | Mirata | qua mi sembra tu ti sia concentrata molto su cosa hai fatto piuttosto che sul problema che vuoi risolvere, forse cercherei di concentrarmi di più su cosa si vuole cambiare e meno su quello che hai fatto di preciso |
| R003 | 14 / 3 | §1.2 · priorità fra raggiungimento del goal e costo del percorso | Struttura | forse metterei prima traversability e poi energy aware nelle motivazioni. la traversabilità ti impedisce di arrivare al goal, mentre energy aware è un fatto di ottimizzazione |
| R004 | 15 / 4 | §1.2 · differenza rispetto ai lavori precedenti | Mirata | qua manca un po' da dire perchè tu fai qualcosa di diverso |
| R005 | 16 / 5 | §1.3 · memoria delle osservazioni e apprendimento della policy | Chiarimento | questo paragrafo però non è ne un constraint ne una assumption, o sbaglio? |
| R006 | 16 / 5 | §1.3 · scelta del lavoro meccanico come misura del costo | Mirata | questa è una assumption, però magari la renderei più esplicita. We work under the assumption that the energy cost considered is the ... o qualcosa di simile |
| R007 | 16 / 5 | §1.3 · distinzione fra ipotesi e vincoli | Struttura | in generale è un po' slegato questo capitolo, mi sto perdendo, prova a concentrarti con il dividere più esplicitamente constraints and assumptions |
| R008 | 16 / 5 | §1.4 · formulazione del contributo sulla navigazione di Spot | Mirata | un po' generico, magari a Spot's navigation strategy that accounts for different terrains, and considers energy efficiency to optimize. |
| R009 | 16 / 5 | Segue R008 | Seguito | o qualcosa di simile |
| R010 | 18 / 7 | §1.5 · frase che presenta il confronto con la letteratura | Mirata | non fila questa frase. |
| R011 | 18 / 7 | §1.5 · scopo dei tre esperimenti | Struttura | puoi non andare così nel dettaglio. "The first experiment is meant to verify if the robot is able to decide based on the surface type, instead of memorizing the map. The secon experiments aims to verify weather the policy is able to increase energy efficiency. While the third one, verifies if the policy can be implemented on a physical robot. |

### Capitolo 2 · State of the art and foundations

[Sorgente LaTeX](RoboticsLaTeX2/Chapter2/chapter2.tex)

| ID | PDF / tesi | Passaggio | Prima lettura | Commento |
| --- | --- | --- | --- | --- |
| R012 | 19 / 8 | §2.1 · unire le due sottosezioni sulla navigazione | Struttura | in generale, e temo tu lo abbia fatto un po' ovunque, non mi piacciono i sotto capitoli così corti, qua sicuramente 2.1.1 non serve e neanche 2.1.2 è molto più efficace riuscire a connetterli senza dividerli, se no sembra un elenco puntato di cose buttate li. Oltre che, almeno per me, è un segnale di utilizzo di ai abbastanza evidente (che non c'è problema, però meglio nascondere un po') |
| R013 | 20 / 9 | §2.1 · ordine di approcci integrati e gerarchici | Struttura | quindi non usi questa strategia? magari allora metti questo e poi parla degli hierarchical che sono quelli che hai usato (sempre senza sotto capitolo) |
| R014 | 21 / 10 | §2.2 · sottosezioni sulle rappresentazioni del terreno | Struttura | togli tutti questi sotto capitoli, c'è veramente troppo poco. come regola generale se scrivi meno di una pagina non hai bisogno di un sotto capitolo |
| R015 | 22 / 11 | §2.2 · esempi di task per le feature visive | Chiarimento | qua magari metterei qualche esempio di task, mi pare poco nel dettaglio |
| R016 | 22 / 11 | §2.3 · introdurre l’apprendimento prima di usarlo | Chiarimento | non hai mai introdotto il learning da nessuna parte |
| R017 | 22 / 11 | §2.3.1 · intestazione sui segnali | Struttura | togliere |
| R018 | 22 / 11 | §2.3.1 · rapporto tra titolo e lavori discussi | Chiarimento | qua il titolo del capitolo è exteroceptive and proprioceptive, però poi quando discuti le varie parti non sembra tu stia parlando di quello. |
| R019 | 22 / 11 | §2.3.1 · corrente della batteria e lavoro ai giunti | Mirata | ripeti cosa faceva l'altro. "Pronav uses directly the battery current, while the system proposed in this thesis calculates the energy using the mechanical work at each joint. ...." |
| R020 | 23 / 12 | §2.3.1 · a quale sistema si riferisce “For Spot” | Chiarimento | in che sistema? VP nav o il tuo? |
| R021 | 23 / 12 | §2.3.2 · intestazione sul self-supervised learning | Struttura | rimuovi |
| R022 | 23 / 12 | §2.3.2 · origine e ruolo dei dati di training | Chiarimento | qua per esempio parli di training data che non hai mai introdotto prima, e non capisco come si collega a prima |
| R023 | 24 / 13 | §2.3.3 · intestazione sulla memoria | Struttura | togliere |
| R024 | 24 / 13 | §2.3.3 · esempio di memoria spaziale | Chiarimento | metterei un esempio di spatial memory, mi fa strano che butti li la definizione e poi non la spieghi |
| R025 | 24 / 13 | §2.4.1 · intestazione sulle misure energetiche | Struttura | togli, non serve |
| R026 | 24 / 13 | §2.4.1 · discretizzazione del lavoro meccanico | Chiarimento | detto così sembra che la tua misura non sia discrete, ma è sicuramente una misura discreta anche la tua |
| R027 | 25 / 14 | §2.4.1 · normalizzazione per distanza percorsa | Struttura | questo mi sembra forse un dettaglio implementativo che non metterei nello stato dell'arte |
| R028 | 25 / 14 | §2.4.2 · intestazione sull’ottimizzazione della locomozione | Struttura | togliere sicuramente, corto |
| R029 | 25 / 14 | §2.4.2 · esempio delle due velocità | Mirata | non capisco questo secondo paragrafo mi sembra vuoto |
| R030 | 25 / 14 | §2.4.3 · intestazione sui costi di navigazione | Struttura | rimuovi, è molto legato a tutto quello che stai dicendo, non c'è bisogno |
| R031 | 25 / 14 | §2.4.3 · lunghezza e costo del percorso | Mirata | non lo hai igà detto sopra? |
| R032 | 26 / 15 | §2.4.3 · costo appreso e ruolo della reward | Mirata | In their method, the learned cost is used to assess the terrain, while on the other hand in this thesis the reward is used to directly learn the navigation, and not to classify the terrain. |
| R033 | 26 / 15 | §2.4.3 · attribuzione a Zhang e uso di “can” | Mirata | non mi torna il can in questo contesto, sembra che tu stia descrivendo il lavoro di Zhang, e allora non can ma includes |
| R034 | 27 / 16 | §2.5.1 · intestazione sulla formulazione del problema | Struttura | togliere |
| R035 | 27 / 16 | §2.5.2 · intestazione su actor–critic, PPO e SAC | Struttura | togliere |
| R036 | 28 / 17 | §2.5.3 · intestazione sul training in simulazione | Struttura | togliere |
| R037 | 28 / 17 | §2.5.3 · ripetibilità della simulazione e parallelismo | Mirata | questo mi sembra un po' scontato |
| R038 | 28 / 17 | §2.5.3 · parallelismo e curriculum | Mirata | anche questo abbastanza scontato |
| R039 | 28 / 17 | §2.5.3 · definizione e tipografia di “critic” | Chiarimento | non hai mai detto cosa è il critic, e secondo me deve essere in corsivo |
| R040 | 28 / 17 | §2.6 · collegare i lavori nel confronto critico | Struttura | prova a integrare meglio, sembra un elenco |

### Capitolo 3 · Methodology

[Sorgente LaTeX](RoboticsLaTeX2/Chapter3/chapter3.tex)

| ID | PDF / tesi | Passaggio | Prima lettura | Commento |
| --- | --- | --- | --- | --- |
| R041 | 30 / 19 | §3.1.1 · intestazione su obiettivo e costo | Struttura | anche qua non mi pare necessario il capitolo, fila anche senza |
| R042 | 31 / 20 | §3.1.2 · intestazione sull’osservabilità | Struttura | il discorso fila abbastanza senza dividere in un nuovo capitolo |
| R043 | 31 / 20 | §3.1.2 · goal noto anche fuori dal campo visivo | Chiarimento | non capisco in che senso |
| R044 | 31 / 20 | §3.1.2 · memoria e aree già osservate | Chiarimento | perchè can? la include o no? qua stai già parlando di come hai implementato le cose |
| R045 | 31 / 20 | §3.1.2 · segnali effettivamente forniti all’actor | Chiarimento | non chiaro |
| R046 | 31 / 20 | §3.1.3 · intestazione su ipotesi e vincoli | Struttura | togli |
| R047 | 32 / 21 | §§3.2.1–2 · modello di Spot e sensori simulati | Struttura | fai solo 3.2.1 e chiamalo "Simulated hardware" |
| R048 | 32 / 21 | Segue R047 | Seguito | o un titolo simile |
| R049 | 38 / 27 | §§3.2.4–5 · moduli software e frequenze | Struttura | chiama questa sezione Software modules e unisci le operating frequencies |
| R050 | 38 / 27 | Fig. 3.7 · DINOv2 e descrizione dei blocchi | Struttura | qua stai descrivendo l'immagine ma DINO non c'è neanche, dovresti spiegare l'immagine una volta che la introduci, ma i singoli blocchi, mentre descrivi i singoli blocchi puoi parlare delle frequenze, è più lineare così |
| R051 | 38 / 27 | §3.2.5 · integrare le frequenze nella descrizione dei moduli | Struttura | integra a sopra |
| R052 | 39 / 28 | Fig. 3.7 · origine dei dati RGB-D | Chiarimento | rgb-d data non arriva direttamente da spot |
| R053 | 39 / 28 | Fig. 3.7 · interazione tra Spot e simulazione | Struttura | dopo spot metti un blocco che si chiama simulazione perchè spot poi interagisce con quella così hai il capitolo per spiegarla bene e spiegare li il costo energetico |
| R054 | 40 / 29 | Fig. 3.7 / §3.3 · percorso del segnale energetico | Chiarimento | qua dici che l'energy cost calcolato è un input della policy, mi sarei aspettata di vederlo sopra nel diagramma |
| R055 | 40 / 29 | §3.3.1 · intestazione sulla potenza ai giunti | Struttura | togliere |
| R056 | 40 / 29 | §3.3.2 · integrazione temporale | Struttura | togli questa sezione |
| R057 | 41 / 30 | §3.3.2 · inizio del calcolo e allineamento al goal | Mirata | toglierei questa parte, non mi sembra rilevante e non hai mai parlato dell'alignment con il goal |
| R058 | 41 / 30 | §3.3.3 · intestazione sugli usi della misura | Struttura | togliere |
| R059 | 41 / 30 | §3.3.3 · significato di reset | Chiarimento | i reset sono quando parte una nuova run? non chiarissimo |
| R060 | 41 / 30 | §3.3.3 · potenza meccanica e assorbimento elettrico | Chiarimento | spiegare meglio, non ho capito cosa vuoi dire |
| R061 | 43 / 32 | §3.4.1 · intestazione sulla preparazione dei dati RGB-D | Struttura | togliere |
| R062 | 44 / 33 | §3.4.2 · intestazione su DINOv2 e PCA | Struttura | togliere |
| R063 | 44 / 33 | §3.4.2 · destinazione del rimando alla Fig. 3.8 | Chiarimento | penso che ti porti all'equazione e non la figure |
| R064 | 44 / 33 | §3.4.3 · intestazione sulla proiezione | Struttura | togliere |
| R065 | 46 / 35 | §3.4.4 · continuità con la costruzione della mappa | Struttura | togliere, stai parlando della stessa cosa di prima |
| R066 | 47 / 36 | §3.5 · capitolo dedicato al task di reinforcement learning | Struttura | io per la reinforcement learning task farei un nuovo capitolo, il 4 |
| R067 | 47 / 36 | §3.5.1 · durata dell’intervallo di decisione | Mirata | già detto |
| R068 | 48 / 37 | §3.5.1 · rimando alla sezione sulle reti | Mirata | metti una reference, non ho idea di quale sia |
| R069 | 48 / 37 | §3.5.1 · allineamento iniziale e tempo residuo | Chiarimento | non hai mai spiegato cosa è |
| R070 | 49 / 38 | §3.5.2 · scelta dei gradi di libertà comandati | Chiarimento | sarebbe da spiegare la scelta di questa dinamica visto che un robot quadrupede può muoversi in tutte le direzioni |
| R071 | 49 / 38 | §3.5.2 · significato di conversione delle azioni | Chiarimento | che conversion? |
| R072 | 49 / 38 | §3.5.2 · vincolo sulla retromarcia | Chiarimento | quindi non può mai tornare indietro? come mai? |
| R073 | 50 / 39 | §3.5.3 · livello della sezione sulla reward | Struttura | questi diventano tutti 4.3 quindi un livello sopra |
| R074 | 50 / 39 | §3.5.3 · pesi di progresso nei diversi training | Struttura | non penso tu abbia mai spiegato questi (e se lo hai fatto lo metterei dopo) qua stai ancora parlando di come hai fatto il setup, poi ci sarà quando dici ho fatto andare 3 run e allora si che mi dai questi dettagli |
| R075 | 50 / 39 | §3.5.3 · funzione della penalità di orientamento | Mirata | metti una funzione, mi sembra complesso forse |
| R076 | 50 / 39 | §3.5.3 · bonus di successo per scenario | Struttura | come prima, i valori li metti quando spieghi esattamente i diversi training |
| R077 | 51 / 40 | §3.5.3 · penalità di fallimento per scenario | Struttura | metti dopo quando parli degli scenari |
| R078 | 51 / 40 | §3.5.4 · inizializzazione dell’episodio | Struttura | questo va quando descrivi i singoli episodi |
| R079 | 51 / 40 | §3.5.4 · criteri di caduta | Struttura | quando descrivi gli esperimenit singoli |
| R080 | 51 / 40 | §3.5.4 · durata sulla mappa estesa | Struttura | questo va quando descrivi gli esperimenti singoli |
| R081 | 51 / 40 | §3.5.4 · durata nella prova indoor | Struttura | quando descrivi gli esperimenti singoli |
| R082 | 52 / 41 | §3.6 · algoritmo usato per ogni esperimento | Struttura | quando usi gli esperimenit singoli |
| R083 | 52 / 41 | §3.6.1 · trattare la normalizzazione con gli input | Struttura | questi contenuti mettili quando parli degli input (ora direi 3.5.1 ma cambierà numero) togli ovviamente il sottocapitolo a quel punto |
| R084 | 52 / 41 | §3.6.1 · differenze di normalizzazione fra PPO e SAC | Struttura | se ci sono cose specifiche ne devi parlare dopo quando parli dei singoli setup |
| R085 | 52 / 41 | §3.6.1 · aggiornamento delle statistiche | Struttura | questo andrà dopo quando parliamo dei singoli training |
| R086 | 52 / 41 | §3.6.2 · descrizione generale della rete | Struttura | questo secondo me non aggiunge nulla di nuovo, puoi quasi eliminarlo tutto, la parte che serve è quella specifica per PPO e SAC che però va dopo |
| R087 | 52 / 41 | §3.6.2 · ripetizione degli input dell’actor | Mirata | già detto |
| R088 | 52 / 41 | §3.6.2 · architetture PPO e SAC | Struttura | questo va nei singoli dopo |
| R089 | 52 / 41 | §3.6.2 · azione deterministica e ripetibilità di una missione | Chiarimento | questa frase non mi convince troppo, è un po' forte e allora mi aspetterei che se scelgo lo stesso identico start e goal in simulaizone ho lo stesso identico comportamento |
| R090 | 53 / 42 | §3.6.3 · intestazione sui critic | Struttura | togliere |
| R091 | 53 / 42 | §3.6.3 · dettagli del critic PPO | Struttura | mettere dopo |
| R092 | 53 / 42 | §3.7 · apertura della procedura di training | Mirata | questo si può togliere |
| R093 | 53 / 42 | §3.7.1 · una trattazione per ciascuno dei tre training | Struttura | questi diventano un livello sopra e ne fai uno per ogni esperimento aggiungendo le informazioni che ti ho detto sopra |
| R094 | 53 / 42 | §3.7.1 · frequenza di alternanza dei layout speculari | Chiarimento | qua spiega ogni quanto cambi i layout |
| R095 | 54 / 43 | §3.7.1 · uso del layout nella mappa estesa | Chiarimento | come prima |
| R096 | 54 / 43 | §3.7.1 · checkpoint della mappa estesa | Struttura | togliere questo, mi sembra una cosa da spiegare dopo |
| R097 | 55 / 44 | §3.7.1 · checkpoint per le prove indoor | Struttura | metterei dopo |
| R098 | 55 / 44 | §3.7.1 · rimando al laboratorio | Mirata | togliere lo dici dopo |
| R099 | 56 / 45 | §3.7.2 · calibrazione comune e preparazione per scenario | Struttura | se sono cose generali riorganizza per metterle prima della descrizione delle scene, se sono cose della scena metti nella sezione corrispettiva |
| R100 | 56 / 45 | §3.7.3 · posizione dei dettagli sugli aggiornamenti | Struttura | togliere, e se è generale metti sopra, se invece è specifico metti i dettagli per ognuno |
| R101 | 57 / 46 | §3.7.4 · generazione delle missioni per scenario | Struttura | metti in ognuno dei tre scenari separato senza sotto sezione |
| R102 | 57 / 46 | Segue R101 · parti comuni del curriculum | Seguito | se invece ci sono dei pezzi generici metti prima |
| R103 | 57 / 46 | §3.7.4 · nota senza testo, con seguito in R104 | Nota vuota | *(senza testo)* |
| R104 | 57 / 46 | Segue R103 · a quale training si applica il curriculum | Seguito | questo per che training è? |
| R105 | 58 / 47 | §3.7.4 · assenza di waypoint e corridoi obbligati | Mirata | lo hai già detto svariate volte |
| R106 | 60 / 49 | §3.7.6 · andamento dell’addestramento per scenario | Struttura | mettili quando parli del training |
| R107 | 60 / 49 | §3.7.6 · transizioni, episodi e scelta del checkpoint | Chiarimento | va spiegato meglio, la differenza tra transitions and episodes? e poi qua dopo aver fatto vedere questo puoi dire per il test ho preso quelli a X transitions perchè (ti ho scritto prima che non c'entrava dove li avevi messi) |
| R108 | 62 / 51 | §3.7.6 · criterio di selezione del modello indoor | Mirata | devi dire questo anche sopra |
| R109 | 62 / 51 | §3.7.7 · collocazione del protocollo di valutazione | Struttura | questo va negli esperimenti però |
| R110 | 62 / 51 | Segue R109 | Seguito | è come hai organizzato gli esperimenti (experimental procedure) |
| R111 | 63 / 52 | §3.8 · scopo della sezione sull’esecuzione | Struttura | non capisco questo capitolo |
| R112 | 64 / 53 | §3.8.1 · collocazione e ripetizioni nella pipeline di inferenza | Struttura | queste sono cose che vanno secondo me negli esperimenti, ma in generale hai già detto tutto, forse rimuoverei |
| R113 | 65 / 54 | §3.8.2 · integrazione con il robot nella procedura | Struttura | va in experimental procedure |
| R114 | 66 / 55 | §3.8.2 · misura di coppia, velocità e potenza | Mirata | già detto |
| R115 | 67 / 56 | §3.8.2 · direzione iniziale del goal nella ricostruzione | Chiarimento | cosa vuol dire? |

### Capitolo 4 · Experiments and results

[Sorgente LaTeX](RoboticsLaTeX2/Chapter4/chapter4.tex)

| ID | PDF / tesi | Passaggio | Prima lettura | Commento |
| --- | --- | --- | --- | --- |
| R116 | 68 / 57 | Cap. 4 · setup e risultati con discussione per ogni esperimento | Struttura | di solito il capitolo esperimenti divide esplicitamente experimental setup e poi i results che hanno la discussione. mi va bene la divisione nei tre grandi tipi di esperimenti, però dentro mi aspetto di vedere experimental setup (anche con le cose sopra che ti ho detto di mettere qua) e una sezione results con tutti i risultati numerici |
| R117 | 68 / 57 | §4.1 · confronto sulla mappa estesa | Struttura | questo lo spieghi dopo però, quando parli di quegli esperimetnti |
| R118 | 69 / 58 | §4.1 · rimando al capitolo di metodologia | Mirata | no need |
| R119 | 69 / 58 | §4.2 · titolo dell’esperimento speculare | Mirata | questo titolo non mi piace, sarebbe meglio un po' più corto |
| R120 | 69 / 58 | §4.2.1 · intestazione sulle coordinate | Struttura | rimuovi |
| R121 | 69 / 58 | §4.2.2 · inizio dei risultati | Struttura | questo già è results |
| R122 | 70 / 59 | §4.2 · numerazione delle dieci prove sulle due mappe | Mirata | non aveva più senso chiamare i primi da 1 a 5 e gli altri da 6 a 10? per me più chiaro, però vedi tu |
| R123 | 71 / 60 | §4.2.2 · calcolo delle medie nelle prove riuscite | Mirata | ma qua sono tutte successful, non serve |
| R124 | 71 / 60 | §4.2.3 · intestazione del confronto energetico | Struttura | togliere |
| R125 | 71 / 60 | §4.2.3 · frase di raccordo dopo l’eventuale fusione | Mirata | inutile se togli il sottocapitolo |
| R126 | 74 / 63 | §4.3 · ripetizione del protocollo della baseline | Mirata | ripetitivo |
| R127 | 74 / 63 | §4.3.1 · inizio dei risultati a 12 m | Struttura | results |
| R128 | 78 / 67 | §4.3.1 · collocazione del confronto statistico a 12 m | Struttura | metterei qua l'analisi statistica per la distanza 12m |
| R129 | 80 / 69 | §4.3.2 · coppie completate nelle categorie 3 e 4 | Chiarimento | spiega meglio, qua per un attimo sembrava che i metodi entrambi ne avessero completate solo due ed ero confusa, visto che è una cosa particolarmente importante puoi evidenziarla di più |
| R130 | 81 / 70 | §4.3.2 · nome uniforme della baseline rettilinea | Mirata | cambi nome a questo set di no policy diverse volte, penso per evitare ripetizioni, ma in questo caso puoi usare sempre lo stesso, anche in corsivo magari per rendere più chiaro a cosa ti riferisci |
| R131 | 82 / 71 | §4.3.2 · collocazione del confronto statistico a 18 m | Struttura | qua metti la statistical comparison solo per quello a 18 |
| R132 | 82 / 71 | §4.3.3 · identificazione dei metodi confrontati | Chiarimento | devi spiegare meglio quali sono i due gruppi |
| R133 | 82 / 71 | §4.3.3 · ruolo delle distanze nel test appaiato | Chiarimento | ma stai comparando 12 e 18? |
| R134 | 83 / 72 | §4.4 · titolo dell’esperimento con Spot | Mirata | Implementation with Spot robot |
| R135 | 83 / 72 | §4.4.1 · intestazione della procedura | Struttura | togliere |
| R136 | 84 / 73 | §4.4.1 · rimando al training indoor | Mirata | described in Section XX |
| R137 | 84 / 73 | §4.4.1 · velocità inviate a Spot | Struttura | qua è il punto giusto dove dirlo ma lo hai già detto prima |
| R138 | 85 / 74 | §4.4.1 · goal, sistema odometrico e posizione iniziale | Chiarimento | da come è scritto sembra che tu dia le coordinate del goal rispetto all'odometry frame, che è nella posizione di start del robot, ma non è così |
| R139 | 85 / 74 | §4.4.1 · misure, marker a terra e tolleranza di posa | Chiarimento | come li hai misurati? e poi non mi sembra sia vero, abbiamo messo i marker per terra apposta |
| R140 | 85 / 74 | §4.4.2 · titolo dei risultati | Struttura | questa si chiama results |
| R141 | 85 / 74 | §4.4.2 · esito delle venti prove | Mirata | Spot sucessfully reaches the goal in all twenty tests. |
| R142 | 85 / 74 | Segue R141 · soglia di arrivo di 55 cm | Seguito | il resto è scontato se dici che si considera arrivato se arriva a 55 cm |
| R143 | 85 / 74 | §4.4.2 · definizione delle medie per prova | Mirata | lo hai già detto ed è veramente scontato |
| R144 | 86 / 75 | Fig. 4.6 · schemi delle quattro configurazioni indoor | Mirata | questa non mi sembra che aggiunga nulla rispetto a quella sotto |
| R145 | 88 / 77 | §4.4.2 · interpretazione della risposta alla superficie verde | Chiarimento | and the results might be influenced by the fact that, even when crossing a green area, the robot perception was unchanged with respect to the gray area. (o qualcosa di simile) |
| R146 | 88 / 77 | §4.4.2 · frase sul numero di prove e sull’analisi statistica | Mirata | togli |

### Capitolo 5 · Conclusions and future work

[Sorgente LaTeX](RoboticsLaTeX2/Chapter5/conclusions.tex)

| ID | PDF / tesi | Passaggio | Prima lettura | Commento |
| --- | --- | --- | --- | --- |
| R147 | 90 / 79 | §5.2 · titolo sui limiti | Mirata | limitations e basta, della validation ne hai parlato sopra |
| R148 | 90 / 79 | §5.2 · layout di training e test nei diversi scenari | Chiarimento | detta così sembra che training e testing avevano la stessa mappa |
| R149 | 91 / 80 | §5.2 · fedeltà della simulazione come limite di applicabilità | Mirata | io aggiungerei che quindi una limitazione all'applicabilità del sistema è la fedeltà della simulazione |
