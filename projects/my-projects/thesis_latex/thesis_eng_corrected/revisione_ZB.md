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

**R002 · Risolta.** Il §1.1 ora mette a fuoco la scelta del percorso e della velocità quando il robot deve decidere prima di attraversare il terreno che ha davanti. Abbiamo ridotto la descrizione dell’architettura e collegato il ruolo delle informazioni esterocettive e propriocettive alla possibilità di ridurre il costo energetico senza classificare esplicitamente i materiali. I dettagli su DINOv2 restano nei capitoli successivi. La domanda di ricerca è invariata.

**R003 · Risolta.** Il §1.2 introduce prima la traversabilità e poi il costo energetico come criterio di scelta tra più percorsi che consentono di raggiungere il goal. Questo ordine chiarisce la priorità del completamento della missione senza suggerire che la policy valuti la traversabilità in una fase separata.

**R004 · Risolta.** Il §1.2 confronta il metodo della tesi con quello di Gan et al., che ordinano le traiettorie dimostrative in base al lavoro meccanico per unità di distanza, e con quello di Zhang et al., che stimano la traversabilità tramite la funzione di valore del controllore di locomozione. Nella tesi, la reward penalizza direttamente il lavoro meccanico ai giunti a ogni intervallo decisionale e la policy riceve la potenza filtrata tra le osservazioni. Gli esperimenti valutano il sistema nel suo insieme e non isolano il contributo della potenza filtrata.

**R005 · Risolta.** Abbiamo eliminato il paragrafo autonomo sulla memoria e sull’apprendimento. Nel §1.3 il vincolo sulle informazioni disponibili ora precisa che durante l’esecuzione la memoria spaziale si aggiorna mentre i pesi della policy restano fissi.

**R006 · Risolta.** Il §1.3 si apre con l’ipotesi che il lavoro meccanico assoluto ai giunti sia una misura adeguata del costo della locomozione per confrontare percorsi e velocità. Il testo distingue questa grandezza dall’energia elettrica prelevata dalla batteria.

**R007 · Risolta.** Abbiamo organizzato il §1.3 in cinque paragrafi. L’ipotesi sul costo energetico e i limiti della simulazione precedono i vincoli sul controllo, sulle informazioni disponibili e sul tempo per completare la missione. Il paragrafo sugli ingressi della policy chiarisce anche che la policy non riceve categorie dei terreni né costi energetici preassegnati.

**R008 (seguito R009) · Risolta.** Il §1.4 si apre descrivendo come la strategia di navigazione di Spot combini percezione visiva e feedback energetico per scegliere percorso e velocità su terreni diversi. La frase esplicita l’obiettivo di ridurre il lavoro meccanico necessario per raggiungere il goal.

**R010 · Risolta.** Nel §1.5 abbiamo riformulato la frase conclusiva della presentazione del capitolo 2. Ora indica esplicitamente che il capitolo si chiude con un confronto tra il metodo proposto e gli studi più vicini alla tesi.

**R011 · Risolta.** Il §1.5 presenta in un solo paragrafo gli obiettivi dei tre esperimenti del capitolo 5. Il primo esamina il ruolo del terreno nella scelta del percorso, il secondo valuta il lavoro meccanico e il successo delle missioni, il terzo verifica il trasferimento della policy al robot reale.

**R012 · Risolta.** Abbiamo eliminato i due titoli delle sottosezioni del §2.1 e raccordato i paragrafi sugli approcci integrati e gerarchici. Il testo conserva i quattro riferimenti bibliografici.

**R013 · Risolta.** Il §2.1 presenta prima gli approcci integrati e poi le architetture gerarchiche. La sezione si chiude spiegando perché, per studiare il costo energetico delle scelte di navigazione, la tesi mantiene fisso il controllore di locomozione.

**R014 · Risolta.** Abbiamo eliminato le tre intestazioni interne al §2.2 e rivisto i raccordi tra geometria, semantica e descrittori visivi. La spiegazione di come distinguere le aree osservate da quelle prive di misure segue ora la definizione della mappa di elevazione. L’esempio di MEM introduce il ruolo delle immagini prima del passaggio alle mappe semantiche.

**R015 · Risolta.** Il §2.2 cita la classificazione delle immagini, la segmentazione semantica e la stima monoculare della profondità come esempi di utilizzo dei descrittori di DINOv2, mantenendo il riferimento a Oquab et al. (2024).

**R016 · Risolta.** L’apertura del capitolo 2 introduce il machine learning prima del §2.1, spiega come il modello usa i dati durante l’addestramento e presenta tre esempi di applicazione alla navigazione. Per gli esempi abbiamo ripreso il riferimento a Sevastopoulos e Konstantopoulos (2022). Il §2.5 conserva la trattazione specifica del reinforcement learning.

**R017 · Risolta.** Abbiamo eliminato il titolo *Exteroceptive and proprioceptive information*. Il §2.3 si apre collegando ciò che il robot osserva prima di attraversare un’area a ciò che misura durante il passaggio.

**R018 · Risolta.** Il paragrafo introduttivo presenta ProNav e VP-Nav come esempi di come un robot possa combinare informazioni visive e feedback propriocettivo per adattare il movimento al terreno.

**R019 · Risolta.** Il §2.3 chiarisce che ProNav usa la corrente della batteria tra i segnali propriocettivi e può scegliere l’andatura. La tesi misura il costo tramite il lavoro meccanico assoluto ai giunti e limita le scelte della policy alle velocità longitudinale e angolare, mantenendo fisso il controllore di locomozione.

**R020 · Risolta.** Nel §2.3 abbiamo sostituito *For Spot* con *In the system developed in this thesis* per chiarire che la frase sul segnale di potenza descrive il sistema sviluppato nella tesi.

**R021 · Risolta.** Abbiamo eliminato il titolo *Self-supervised learning from robot–terrain interaction* e introdotto il concetto nel testo prima dell’esempio di Wellhausen et al.

**R022 · Risolta.** Il §2.3 chiarisce come le misure raccolte durante il movimento possano fornire dati di addestramento. L’esempio di Wellhausen et al. mostra come associare le misure di contatto alle immagini del terreno attraversato.

**R023 · Risolta.** Abbiamo eliminato il titolo *Observation memory and adaptation during navigation*. Il raccordo introduce l’uso delle osservazioni raccolte durante la missione in corso e prepara l’esempio della mappa di elevazione.

**R024 · Risolta.** Il §2.3 si chiude con l’esempio di una rotazione del robot. Se una porzione di terreno già osservata esce dal campo visivo della telecamera ma rimane nella griglia locale, la policy può ancora usare i descrittori visivi e geometrici memorizzati per scegliere l’azione successiva.

**R025 · Risolta.** Abbiamo eliminato il titolo *Energy quantities and efficiency measures*. Il §2.4 si apre distinguendo l’energia elettrica prelevata dalla batteria dal lavoro meccanico ai giunti.

**R026 · Risolta.** Il §2.4 chiarisce che anche Gan et al. (2022) usano il lavoro meccanico assoluto ai giunti. Entrambi i metodi stimano il lavoro a partire da campioni discreti. La frase successiva descrive il calcolo di Gan et al. e il §3.3 spiega l’integrazione numerica adottata nella tesi.

**R027 · Risolta.** Abbiamo eliminato dal §2.4 il paragrafo sulla normalizzazione del lavoro e sulla selezione delle missioni per il confronto. Il §3.3.1 descrive il calcolo del lavoro per metro e il §5.3.1 specifica quali coppie di prove entrano nel confronto statistico. Nel §2.4 resta l’esempio numerico che distingue il lavoro per metro dal lavoro totale.

**R028 · Risolta.** Al posto del titolo *Energy optimization in locomotion*, una frase introduce i due livelli a cui si può migliorare l’efficienza energetica, locomozione e navigazione.

**R029 · Risolta.** Abbiamo tolto dal §2.4 l’esempio della stessa superficie attraversata a due velocità diverse. Il §3.3.1 approfondisce il rapporto tra velocità e lavoro meccanico con le prove sui diversi terreni.

**R030 · Risolta.** Abbiamo eliminato il titolo *Navigation and planning with energy costs* mantenendo invariati il testo e l’ordine dei paragrafi sui costi dei percorsi.

**R031 · Risolta.** Abbiamo eliminato il paragrafo che ripeteva il ruolo della lunghezza del percorso e delle superfici attraversate. Una frase collega ora le scelte di navigazione e lo sforzo meccanico allo studio di Gan et al. sulla traversabilità.

**R032 · Risolta.** Nel §2.4 abbiamo riportato alla lettera la frase proposta dalla revisora per confrontare il costo appreso da Gan et al. con il ruolo della reward nella tesi.

**R033 · Risolta.** Nel paragrafo su Zhang et al. abbiamo sostituito “can include” con “includes”.

**R034 · Risolta.** Abbiamo eliminato il titolo *Decision problem formulation and partial observability*. Il §2.5 passa direttamente dalla definizione di reinforcement learning alla sequenza di comandi di Spot.

**R035 · Risolta.** Abbiamo eliminato il titolo *Actor–critic learning and the principles of PPO and SAC*. La definizione dell’actor introduce già il paragrafo sugli algoritmi actor–critic.

**R036 · Risolta.** Abbiamo eliminato il titolo *Simulation training and the use of privileged information*.

**R037 · Risolta.** Abbiamo eliminato le osservazioni generiche sulla ripetibilità delle missioni e sul controllo delle superfici in simulazione.

**R038 · Risolta.** Abbiamo eliminato la frase sul parallelismo e collegato il *curriculum* di addestramento all’aumento progressivo della distanza tra partenza e obiettivo nei due esperimenti con SAC.

**R039 · Risolta.** Nel §2.5 abbiamo introdotto il *critic* come una seconda rete neurale che stima la ricompensa cumulativa attesa. Come per l’actor, il termine compare in corsivo alla prima definizione.

**R040 · Risolta.** Il primo paragrafo del §2.6 ora collega i quattro lavori attraverso il feedback del robot e confronta il ruolo della stima di traversabilità nei diversi approcci. Abbiamo mantenuto le quattro citazioni e la tabella.

**R041 · Risolta.** Il §3.1, *Problem formulation*, si apre direttamente con l’obiettivo di navigazione. Abbiamo eliminato il titolo *Navigation objective and energy cost*.

**R042 · Risolta.** Abbiamo eliminato il titolo *Available information and partial observability*. La descrizione delle informazioni disponibili alla policy segue quella della funzione di reward.

**R043 · Risolta.** Il §3.1 chiarisce che il sistema riceve le coordinate del goal e le esprime rispetto al robot. La policy dispone quindi della direzione e della distanza del goal anche quando la telecamera non lo inquadra. Le informazioni sul terreno lungo il percorso derivano invece dalle osservazioni disponibili.

**R044 · Risolta.** Il §3.1 chiarisce che la griglia locale include le aree già osservate che sono uscite dal campo visivo della telecamera, purché rientrino nei confini attuali della griglia. Come descritto nel §3.4, la memoria spaziale conserva i dati fino al reset della missione.

**R045 · Risolta.** Il §3.1 distingue le posizioni e le velocità dei singoli giunti utilizzate dal controllore di locomozione dal valore di potenza meccanica filtrata ricevuto dalla policy di navigazione. Chiarisce inoltre che la griglia locale fornisce descrittori visivi e geometrici senza etichette esplicite dei materiali.

**R046 · Risolta.** Abbiamo eliminato il titolo *Operating assumptions and constraints* e collegato le osservazioni della policy alla scelta delle velocità longitudinale e angolare. La frase sui pesi fissi durante i test rimane alla fine del paragrafo precedente.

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

**R064 · Risolta.** Abbiamo tolto il titolo sulla proiezione spaziale. La frase dopo la Fig. 3.8 introduce la retroproiezione del pixel in 3D a partire dalla profondità, prima dell’equazione del modello a foro stenopeico.

**R065 · Risolta.** Abbiamo tolto il titolo sulla costruzione della mappa locale. Il §3.4 collega ora i descrittori geometrici delle celle alla griglia letta dalla policy.

**R066 · Risolta.** Il capitolo 3 termina con la rappresentazione dell’ambiente. Il nuovo capitolo 4, *Reinforcement learning for navigation*, raccoglie il task, le reti, l’addestramento e l’esecuzione della policy. Il §1.5 presenta ora i sei capitoli. Gli esperimenti e le conclusioni sono numerati come capitoli 5 e 6.

**R067 · Risolta.** L’apertura del capitolo 4 definisce l’episodio e indica quando termina. La durata dell’intervallo di decisione è già riportata nel §3.2.1.

**R068 · Risolta.** La descrizione degli ingressi anticipa la normalizzazione, ora spiegata nello stesso §4.1 dopo la tabella delle osservazioni. Per il trattamento delle coordinate del goal, il testo rimanda al §4.6.2.

**R069 · Risolta.** Il §4.1 spiega che, quando Spot deve orientarsi verso il goal prima di attivare la policy, il tempo della rotazione è incluso nel limite della missione.

**R070 · Risolta.** Il §4.2 spiega perché la policy comanda l’avanzamento e la rotazione. La camera frontale osserva il terreno nella direzione di avanzamento. Ruotando sul posto, Spot può inquadrare il terreno da percorrere prima di avanzare.

**R071 · Risolta.** Il §4.2 precisa che l’equazione trasforma le due componenti dell’azione della policy, limitate all’intervallo da −1 a 1, nei comandi di velocità inviati al controllore di locomozione.

**R072 · Risolta con R070.** La stessa spiegazione si applica alla retromarcia. Il terreno dietro al robot può essere fuori dal campo visivo attuale, con osservazioni precedenti o celle ancora inesplorate. L’intervallo del comando longitudinale, da zero a 1,6 m/s, esplicita il vincolo subito dopo l’equazione.

**R073 · Risolta.** Le quattro parti della definizione del task sono ora sezioni del capitolo 4. La funzione di ricompensa è al §4.3 e il rimando dal capitolo 3 porta direttamente a quella sezione.

**R074 · Risolta.** Il §4.3 spiega il ruolo del peso del progresso e rimanda alla tabella delle configurazioni nel §4.6.6. La tabella riporta il valore per ciascuno dei tre training.

**R075 · Risolta.** Il §4.3 esprime con una funzione a tratti la penalità di orientamento nei due scenari SAC. Il termine è nullo fino a 110° e scende linearmente a −0,4 punti a 180°. Resta nullo nello scenario speculare e durante l’allineamento iniziale.

**R076 · Risolta.** Il §4.3 indica quando si applica il bonus di successo. I valori per scenario sono nella riga *Success bonus* della tabella delle configurazioni nel §4.6.6.

**R077 · Risolta.** Il §4.3 indica quando si applica la penalità di fallimento. I valori per scenario sono nella riga *Failure penalty* della stessa tabella.

**R078 · Risolta.** Il §4.4 descrive le operazioni comuni all’inizio di un episodio simulato. L’apertura del §4.6 specifica che nei due esperimenti SAC l’episodio fallisce se l’allineamento iniziale supera 12 s.

**R079 · Risolta.** Il §4.4 indica che una caduta termina l’episodio. I §§4.6.3 e 4.6.4 riportano le soglie per lo scenario speculare e la mappa estesa, rispettivamente. Il testo precisa che i criteri della mappa estesa valgono anche per lo scenario simulato usato per addestrare la policy dei test in laboratorio.

**R080 · Risolta.** Il §5.3 presenta il limite di tempo delle prove sulla mappa estesa subito dopo la descrizione della scelta delle coppie start–goal. Il paragrafo sul curriculum continua a rimandare alla stessa equazione.

**R081 · Risolta.** Il §5.4 indica che la formula usa limiti di 60 e 90 s nelle prove in laboratorio. Con il goal a 3 m, la durata massima di ogni prova è 60 s.

**R082 · Risolta.** Il §4.5 introduce i ruoli di actor e critic. L’algoritmo adottato è indicato per ciascuno scenario nei §§4.6.3–4.6.5 e nella tabella delle configurazioni.

**R083 · Risolta.** Le regole comuni di normalizzazione sono nel §4.1, subito dopo la tabella delle osservazioni. La sottosezione dedicata alla normalizzazione è stata rimossa dal §4.5.

**R084 · Risolta.** Il §4.6.2 descrive la normalizzazione delle coordinate del goal accanto alla procedura di ciascun algoritmo.

**R085 · Risolta.** Il §4.6.2 spiega quando si aggiornano o si applicano le statistiche in PPO e SAC. Il §4.1 precisa che le statistiche salvate con la policy restano fisse durante la valutazione e l’esecuzione.

**R086 · Risolta.** Abbiamo eliminato il titolo *Policy network and fusion of input modalities*. Il §4.5 conserva le caratteristiche comuni ai due actor (strati completamente connessi e attivazione ELU) e rimanda ai §§4.6.3 e 4.6.4 per le differenze tra le architetture.

**R087 · Risolta.** Il §4.5 evita di ripetere la costruzione della mappa e le dimensioni degli ingressi, già descritte nei §§3.4 e 4.1. Con R112 il rimando al §3.4 sulla pipeline percettiva è passato dal §4.7.1 al §5.1.

**R088 · Risolta.** I §§4.6.3 e 4.6.4 descrivono la fusione degli ingressi e le dimensioni degli strati dell’actor PPO nello scenario speculare e dell’actor SAC nello scenario esteso. Il §4.6.5 richiama la stessa architettura a due rami usata nello scenario esteso.

**R089 · Risolta.** Il §4.5 chiarisce che durante i test l’actor sceglie l’azione in modo deterministico in base all’osservazione corrente. Due missioni con la stessa partenza e lo stesso obiettivo possono comunque seguire traiettorie diverse, perché le osservazioni possono variare durante l’esecuzione.

**R090 · Risolta.** Abbiamo eliminato il titolo *Critics and privileged information*. La descrizione delle informazioni privilegiate comuni ai critic segue quella dell’actor nel §4.5. Il rimando dal §4.1 punta a questo passaggio.

**R091 · Risolta.** Nel §4.6.3 abbiamo spostato la descrizione del critic PPO subito dopo quella dell’actor nello scenario speculare. Per coerenza abbiamo fatto lo stesso per i due critic SAC nello scenario esteso (§4.6.4). Il §4.6.5 richiama le architetture dell’actor e di entrambi i critic usati durante l’addestramento. Il §4.6.2 rimanda al §4.6.3 per il calcolo del vantaggio usato nell’aggiornamento PPO.

**R092 · Risolta.** Abbiamo eliminato il paragrafo introduttivo del §4.6. Dell’introduzione abbiamo conservato le due frasi sulla raccolta di esperienze in parallelo e sulla gestione separata di stato, obiettivo e memoria percettiva. Ora aprono il §4.6.2, prima della definizione di transizione.

**R093 · Risolta.** Il §4.6, *Training configurations and procedures*, dedica una sottosezione a ciascun esperimento. I §§4.6.3–4.6.5 presentano nell’ordine lo scenario speculare, la mappa estesa e l’addestramento per il trasferimento al robot reale. Abbiamo adattato le frasi iniziali e i rimandi interni.

**R094 · Risolta.** I due layout sono usati contemporaneamente per tutto l’addestramento. Ciascuno è assegnato a 16 dei 32 ambienti paralleli, quindi non c’è un cambio di mappa a intervalli di tempo o di episodi. Il §4.6.3 lo precisa subito dopo la descrizione delle mappe e indica come sono definiti la difficoltà e i punti di partenza e di arrivo.

**R095 · Risolta.** Il §4.6.4 chiarisce che tutti gli ambienti paralleli usano lo stesso layout della mappa estesa per l’intera durata dell’addestramento. Tra gli episodi cambiano le posizioni di partenza e di arrivo.

**R096 · Risolta.** Abbiamo eliminato dal §4.6.4 la sola frase evidenziata sul checkpoint della mappa estesa. Il valore di 423.065 transizioni resta nella tabella delle configurazioni del §4.6.6 e nel §5.3.

**R097 · Risolta.** Abbiamo eliminato la frase sul checkpoint dalla descrizione della mappa simulata. Ora la parte finale del §4.6.5 spiega perché è stato scelto il modello salvato a 912.178 transizioni e ne confronta i risultati con quelli del modello finale. Il valore resta anche nella tabella del §4.6.6.

**R098 · Risolta.** Abbiamo eliminato dal §4.6.5 la frase che anticipava le prove in laboratorio, già descritte nel §5.4. Il paragrafo si chiude con il rimando alla Figura 4.5, che mostra la mappa simulata usata per l’addestramento.

**R099 · Accolta in parte e applicata.** Il §4.6.1, *Component calibration and training preparation*, precede la descrizione dei tre esperimenti. L’apertura del §4.6 presenta i tre scenari. Abbiamo mantenuto insieme la procedura comune e le differenze nella raccolta dei dati per facilitare il confronto tra le calibrazioni. I singoli esperimenti seguono nei §§4.6.3–4.6.5.

**R100 · Accolta in parte e applicata.** Abbiamo spostato *Network updates* nel §4.6.2, subito dopo la calibrazione e prima dei tre scenari. Tenere insieme le procedure di PPO e SAC facilita il confronto ed evita di ripetere la descrizione degli aggiornamenti SAC per la mappa estesa e per il trasferimento al robot reale.

**R101 (seguito R102) · Accolta e applicata.** Abbiamo eliminato la sottosezione *Mission generation and curriculum*. L’apertura del §4.6 spiega la motivazione del curriculum, le regole di avanzamento e l’allineamento iniziale comuni ai due esperimenti SAC. Il §4.6.3 chiarisce che nello scenario speculare la difficoltà resta costante. Il §4.6.4 descrive la scelta dei punti di partenza e di arrivo e le cinque fasi sulla mappa estesa. Il §4.6.5 presenta le quattro fasi per il trasferimento al robot reale.

**R103 (seguito R104) · Risolta.** Il curriculum si applica ai due esperimenti SAC, con cinque fasi sulla mappa estesa (§4.6.4) e quattro per il trasferimento al robot reale (§4.6.5). Nello scenario speculare la difficoltà rimane costante durante l’addestramento con PPO (§4.6.3). La riorganizzazione per R101–R102 chiarisce già questa distinzione all’inizio del §4.6 e nei singoli scenari, quindi non sono servite altre modifiche.

**R105 · Risolta.** Nel §4.6.4 abbiamo eliminato la ripetizione sui punti intermedi e sui corridoi obbligati. Il paragrafo sulla scelta di partenza e arrivo precisa che il generatore delle missioni non verifica se esista un percorso percorribile tra i due punti.

**R106 · Risolta.** La parte introduttiva del §4.6 spiega come leggere le curve di apprendimento e come si calcola la media mobile su 50 episodi. Ogni scenario si conclude con la propria curva e il relativo commento, nei §§4.6.3–4.6.5 (Figure 4.2, 4.4 e 4.6). Abbiamo eliminato la sottosezione *Training progress* e i titoli che ripetevano i nomi degli scenari.

**R107 · Risolta.** Il §4.6 distingue l’episodio, che copre una missione dall’inizializzazione alla conclusione, dalla transizione, che corrisponde a un singolo passo di navigazione. Il §4.6.3 indica che per lo scenario speculare è stato usato il modello finale a 100.000 transizioni. Il §4.6.4 collega il checkpoint indicato per la mappa estesa (423.065 transizioni) alla vicinanza al picco della media mobile su 50 episodi della Figura 4.4. Il §4.6.5 motiva la scelta del checkpoint per il robot reale sulla base delle valutazioni periodiche.

**R108 · Già recepita con R107.** Il §4.6.6 riepiloga i criteri di selezione per ciascun esperimento. Per il trasferimento al robot reale, tra i checkpoint valutati nell’ultima fase del curriculum è stato privilegiato il tasso di successo e, a parità di successo, il minor lavoro meccanico medio nelle missioni completate. Il §4.6.5 riporta il confronto tra il checkpoint scelto a 912.178 transizioni e quello finale.

**R109 (seguito R110) · Risolta.** Il protocollo di valutazione finale dell’ex §4.6.7 è ora nel capitolo 5. Il §5.1, *Evaluation methodology*, riunisce le definizioni di missione e prova, i criteri di successo, le metriche e il principio di comparabilità delle prove, con il riferimento a Henderson et al. Il §4.6.6 conserva la valutazione periodica durante l’addestramento e i criteri di selezione dei checkpoint.

**R111 · Risolta.** Il capitolo 4 si conclude con la selezione dei checkpoint (§4.6.6). I dettagli di inferenza sono stati distribuiti con R112 e l’integrazione con Spot è confluita nella procedura sperimentale con R113. Il §1.5 rispecchia il nuovo ordine.

**R112 · Risolta.** Rimossa la sottosezione *Inference pipeline and command handling*. Il §4.6 precisa quale azione precedente riceve la policy dopo l’allineamento. Il §5.1 riassume il caricamento dei parametri e distingue l’actor dalla pipeline percettiva. Il §5.4.1 descrive l’estrazione dei pesi e delle statistiche di normalizzazione dal checkpoint selezionato e il caricamento separato della PCA. Il riferimento a TorchScript è stato tolto perché riguardava l’esportazione automatica di fine addestramento. Per le prove su Spot il programma ricostruisce l’actor in PyTorch con i pesi del checkpoint scelto.

**R113 · Risolta.** Il §5.4.1 descrive il montaggio della ZED 2, l’inclinazione di Spot, i segnali ROS 2 e la riduzione dei comandi di velocità. Le due fotografie documentano il supporto della telecamera e il corridoio. L’autrice ha confermato che le luci dell’area di prova erano spente in tutte e venti le prove. Nella fotografia del corridoio erano accese per mostrare la scena.

**R114 · Risolta.** Il §5.4.1 rimanda al §3.3 per il calcolo della potenza e precisa che sul robot reale si usano gli intervalli effettivi tra le misure consecutive per calcolare il lavoro. Restano indicate le frequenze configurate per le decisioni e la pubblicazione dei comandi.

**R115 · Risolta.** Per confrontare le traiettorie nei grafici, si traslano e si ruotano le posizioni ricostruite dall’odometria. In ogni grafico la partenza coincide con l’origine, il goal si trova in (0, 3) m e l’asse orizzontale è positivo verso la destra iniziale di Spot. Il §5.4.1 usa questi assi anche per definire la rotazione e lo scostamento laterale massimi.

**R116 · Risolta.** I §§5.2, 5.3 e 5.4 dedicano a ciascun esperimento una sottosezione *Experimental setup* e una *Results and discussion*. Il §5.2.1 spiega come le traiettorie sull’asfalto guidano le prove sulle rocce. Il §5.4.1 identifica il pavimento libero come riferimento per le tre posizioni del cartoncino.

**R117 · Risolta.** Il §5.3.1 descrive il confronto tra policy e navigazione rettilinea sulla mappa estesa, le condizioni comuni alle due prove e i criteri per il confronto statistico. I §§5.3.2 e 5.3.3 presentano i risultati e i confronti statistici rispettivamente a 12 e 18 m.

**R118 · Già recepita con R109.** Nella fusione dei criteri comuni è stato eliminato il rimando generico al capitolo di metodologia per la costruzione delle mappe e l’addestramento.

**R119 · Risolta.** Il titolo del §5.2 è stato abbreviato in *Mirrored scenario*, riprendendo la terminologia del capitolo 4. Il testo della sezione è invariato.

**R120 · Già recepita con R116.** Il §5.2.1, *Experimental setup*, descrive la scelta delle coordinate subito dopo la presentazione delle due mappe. L’intestazione autonoma *Choice of coordinates* è stata rimossa.

**R121 · Già recepita con R116.** Il §5.2.2, *Results and discussion*, si apre con le traiettorie ottenute con la policy (Figura 5.1). I dati delle prove seguono nelle Tabelle 5.1 e 5.2.

**R122 · Risolta.** Il §5.2 assegna alle missioni i numeri da 1 a 10 e aggiunge la lettera della mappa per identificare la prova (*Run ID*). La Figura 5.1 e le Tabelle 5.1 e 5.2 riportano 1A–5A e 6B–10B per le prove con la policy. Le Tabelle 5.4 e 5.5 riportano 1B–5B e 6A–10A per le prove guidate sulle rocce. Le cadute corrispondono a 4B e 6A. La Tabella 5.6 raggruppa le missioni per numero (1–5 e 6–10). Le dieci coppie hanno le stesse coordinate di partenza e arrivo. Per le missioni 1–5 il testo precisa che le traiettorie e i comandi di riferimento provengono dalle prove originali, mentre la Tabella 5.1 riporta le misure confermate della ripetizione su asfalto.

**R123 · Già recepita con R116.** Nel §5.2.2 è stata tolta la precisazione sulle medie delle sole prove riuscite perché Spot ha completato tutte e dieci le prove con la policy. Il §5.2.1 mantiene il criterio per il confronto tra asfalto e rocce, in cui soltanto otto missioni sono riuscite su entrambe le superfici.

**R124 · Già recepita con R116.** Rimossa l’intestazione *Energy comparison between asphalt and rocks*. Il §5.2.1 descrive le dieci prove aggiuntive sulle rocce e il §5.2.2 presenta i risultati e il confronto energetico nelle Tabelle 5.4–5.6.

**R125 · Già recepita con R116.** Eliminate le due frasi che ripetevano la scelta dell’asfalto all’inizio del confronto energetico. Il §5.2.1 introduce le prove aggiuntive spiegandone lo scopo.

**R126 · Risolta.** Il §5.3.1 presenta in due frasi le 80 missioni, le 160 prove e le condizioni comuni ai due metodi. La descrizione del funzionamento della baseline rettilinea compare solo nel paragrafo successivo.

**R127 · Risolta.** I risultati a 12 m iniziano nel §5.3.2, *Results and discussion – 12 m*. La procedura comune alle due distanze resta nel §5.3.1.

**R128 · Risolta.** Il §5.3.2.2 presenta il confronto statistico a 12 m subito dopo l’analisi delle traiettorie. La Tabella 5.10 riporta il risultato sulle 19 coppie di prove completate con entrambi i metodi.

**R129 · Risolta.** Il §5.3.3 chiarisce che, a 18 m, in ciascuna delle categorie 3 e 4 la policy completa tutte e dieci le missioni e la baseline rettilinea ne completa due. Solo queste due missioni per categoria consentono di confrontare il lavoro meccanico dei due metodi.

**R130 · Risolta.** Il §5.3.1 introduce in corsivo *learned policy* e *straight-line baseline*. Le occorrenze successive sono in tondo. Il testo, le didascalie e l’Appendice A usano gli stessi nomi, abbreviati in *policy* e *baseline* quando il riferimento è già chiaro. Le espressioni geometriche *straight line* e *start–goal segment* restano dove indicano la retta o il segmento tra partenza e arrivo.

**R131 · Risolta.** Il §5.3.3.2 presenta il confronto statistico a 18 m dopo l’analisi delle traiettorie a questa distanza. La Tabella 5.14 riporta il risultato sulle 11 coppie di prove completate con entrambi i metodi.

**R132 · Risolta.** Il §5.3.1 identifica i due metodi confrontati. Ogni coppia contiene la prova con la policy appresa e quella con la baseline rettilinea per la stessa missione. Il risparmio è la differenza tra il lavoro della baseline e quello della policy.

**R133 · Risolta.** A ogni distanza un test t appaiato bilaterale verifica se la differenza media di lavoro tra i due metodi è diversa da zero. I due test sono separati e non confrontano le distanze fra loro. Le conclusioni rimandano a entrambe le tabelle.

**R134 · Risolta.** Il §5.4 si intitola ora *Implementation on Spot*. Il titolo esplicita che la policy addestrata in simulazione è stata eseguita su Spot.

**R135 · Valutata e chiusa senza ulteriori modifiche.** Con R116 abbiamo sostituito *Scene and procedure* con *Experimental setup*. Manteniamo il titolo del §5.4.1 perché, come negli altri due esperimenti, permette di distinguere la descrizione delle prove dai risultati e dalla loro discussione.

**R136 · Risolta.** Nel §5.4.1 la frase sull’addestramento con SAC sulle superfici grigia e verde rimanda al §4.6.5, *Training for transfer to the real robot*.

**R137 · Già recepita con R113.** Il §5.4.1 è l’unico punto in cui si spiega che i comandi di velocità longitudinale e angolare sono stati divisi per cinque prima dell’invio a Spot. La descrizione duplicata nel capitolo sulla metodologia è stata rimossa.

**R138 · Risolta.** In tutte e venti le prove il goal è stato assegnato 3 m davanti a Spot nel sistema di riferimento del corpo. Il nodo di navigazione usa la posizione e l’orientamento iniziali del robot per convertire il goal in un punto fisso nel sistema odometrico. Il §5.4.1 distingue questo passaggio dalla scelta dell’origine dei grafici spiegata in R115.

**R139 · Risolta.** Dal §5.4.1 abbiamo eliminato la frase che indicava un errore massimo di 5 cm nel posizionamento di Spot e del cartoncino. Non abbiamo trovato una misura che giustificasse questo limite.

**R140 · Già recepita con R116.** Il §5.4.2 si intitola *Results and discussion*. Il titolo segue la stessa convenzione degli altri esperimenti e comprende anche l’interpretazione delle traiettorie osservate.

**R141 (seguito R142) · Risolta.** Il §5.4.2 riporta che Spot ha raggiunto il goal in tutte e venti le prove. Abbiamo eliminato l’intervallo delle distanze finali e la spiegazione del punto di arresto delle traiettorie. Il §5.4.1 definisce già la soglia di 55 cm e la Fig. 5.8 mostra la regione di arrivo.

**R143 · Risolta.** La definizione della velocità media era già stata eliminata dal §5.4.2. Per coerenza con la descrizione delle prove, ora usiamo *configuration* anche nella frase che introduce la Tabella 5.16, nella didascalia e nell’intestazione della prima colonna.

**R144 · Risolta.** Abbiamo eliminato la figura con i soli schemi e i relativi rimandi. La nuova Fig. 5.7 mostra le traiettorie nelle quattro configurazioni. La didascalia ne indica l’ordine e spiega che il rettangolo verde rappresenta il cartoncino.

**R145 · Risolta.** Il §5.4.2 chiarisce che il cartoncino riproduce il contrasto visivo della simulazione e che in laboratorio manca la forza che si oppone al moto sulla superficie verde. Questa differenza potrebbe influenzare il segnale di potenza ai giunti ricevuto dalla policy e quindi la navigazione. Le sole traiettorie non permettono di stabilire se il costo energetico abbia influito sulla scelta del percorso.

**R146 · Risolta.** Abbiamo eliminato dal §5.4.2 la frase sul numero di prove necessarie per un’analisi statistica. Il capitolo si chiude con i risultati osservati nelle quattro configurazioni.

**R147 · Risolta.** Abbiamo abbreviato il titolo del §6.2 in *Limitations*. La sezione continua a trattare sia i limiti del metodo sia quelli della validazione sperimentale.

**R148 · Risolta.** Il §6.2 chiarisce che, per l’esperimento sulla mappa estesa, la disposizione dei terreni era diversa tra addestramento e test. Tutte le prove finali si sono svolte sulla stessa mappa di test. Per verificare se i benefici osservati si mantengono con altre disposizioni dei terreni occorre ripetere il confronto su ulteriori mappe.

**R149 · Risolta.** Nel §6.2, dopo l’esempio del cartoncino verde, abbiamo chiarito che l’applicabilità del sistema in ambienti reali dipende dalla fedeltà con cui la simulazione riproduce le proprietà visive e fisiche del terreno.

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
