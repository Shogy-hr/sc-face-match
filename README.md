# SC Face Match

Iz 1–3 fotografije tvoje glave alat složi **najbliže moguće lice u Star Citizen DNA sustavu** i spremi ga kao `.chf` lik koji igra učitava.

> Neslužbeni fan alat, nije povezan s Cloud Imperium Games. Radi lokalno na tvom računalu – fotografije nigdje ne odlaze.

## Kako radi

Star Citizen lice ne modelira slobodno: za svaki od 13 dijelova lica (obrve, oči, nos, uši, obrazi, usta, čeljust, čelo, vrat) miješa do **4 glave** iz DNA bazena skeniranih glava. Alat:

1. iz tvoje instalacije igre izveze svaku DNA glavu (preko [StarBreaker](https://github.com/diogotr7/StarBreaker)), renderira je iz tri kuta i na njoj prepozna 468 točaka lica ([MediaPipe](https://ai.google.dev/edge/mediapipe));
2. iste točke prepozna na tvojim fotografijama (lijevo / sprijeda / desno) i spoji ih u jedan 3D oblik;
3. za svaki dio lica traži kombinaciju do 4 glave koja najbolje odgovara;
4. zapiše rezultat u kopiju tvog izvezenog lika – **kosa, boja kože, oči i ostalo ostaju kakvi jesu**, mijenja se samo DNA.

Rezultat je najbliži mogući *unutar onoga što igra dopušta* – ne 1:1 kopija. Kad CIG doda nove glave, ponovno izgradi knjižnicu i rezultati se poboljšaju.

## Instalacija (Windows)

1. Instaliraj [Python 3.12](https://www.python.org/downloads/) (označi *Add python.exe to PATH*).
2. Preuzmi ovaj repozitorij (zeleni gumb **Code → Download ZIP**, ili `git clone`) i raspakiraj.
3. Dvoklik na **`install.bat`** – napravi okruženje, instalira pakete i preuzme StarBreaker.

### StarBreaker s izvozom glava
Alat treba naredbu `starbreaker chf to-glb`, koja postoji u najnovijem StarBreaker kodu, ali **ne u službenoj verziji v0.3.2**. Dva načina da je dobiješ:

- **A – GitHub (preporučeno):** u svom forku/repozitoriju ovog alata otvori *Actions → build-starbreaker → Run workflow*. Za ~15 min nastane release `starbreaker-latest`, a gumb *Preuzmi StarBreaker* ga sam povuče. Workflow se ponavlja svaki tjedan, pa StarBreaker ostaje svjež.
- **B – lokalno:** dvoklik na **`build-starbreaker.bat`** – instalira Rust i C++ alate (~5 GB, 10–30 min) i izgradi StarBreaker na tvom PC-u.
4. Dvoklik na **`start.bat`** – otvori se sučelje u pregledniku (`http://127.0.0.1:7860`), bez crnog prozora. Alat se sam ugasi par sekundi nakon što zatvoriš zadnju karticu (osim dok gradi knjižnicu). Ako nešto ne radi, `start-debug.bat` ga pokreće s vidljivim prozorom, a zapis je u `logs/app.log`.

**Ažuriranje:** dvoklik na **`Update SC-FMtool.bat`**. Skine najnoviju verziju s GitHuba i zamijeni samo kod; postavke, knjižnica glava, gotovi likovi, StarBreaker i `.venv` ostaju.

## Korištenje

### Jednom: odaberi igru
U kartici **1. Postavljanje** pod **Igra** odaberi mapu igre (`...\Roberts Space Industries\StarCitizen`, alat ponudi one koje nađe) i verziju (**LIVE**, PTU…), pa klikni **Koristi ovu igru**. Iz toga alat sam nađe `Data.p4k` i tvoje izvezene likove. Svaka verzija ima svoju knjižnicu glava.

### Jednom po verziji: knjižnica glava
1. U igri otvori character creator, napravi lik željenog spola i **izvezi ga** (kosa ne smeta – alat je sam preskače) (završi u `StarCitizen\LIVE\user\client\0\CustomCharacters`).
2. U kartici **1. Postavljanje** odaberi taj lik i klikni **Izgradi knjižnicu glava**. Traje nekoliko minuta.
3. Ponovi nakon patcha koji doda nove glave (označi *Ponovno izvezi sve glave*). Za drugi spol izgradi zasebnu knjižnicu.

### Novo sučelje
`start.bat` otvara aplikaciju u pregledniku: **Novi lik** (spol → fotografije → prilagodi → gotov lik), **Moji likovi** i **Postavke**. Glave iz igre pripremaju se same pri prvom liku svakog spola. Staro sučelje: `.venv\Scripts\python -m scfacematch classic`.

### Svaki put: novi lik
1. Napravi 3 fotografije: glava ~30° **lijevo**, **ravno**, ~30° **desno**. Dobro svjetlo, neutralan izraz, bez naočala, kosa s lica.
2. U kartici **2. Napravi lik** učitaj ih, odaberi predložak (tvoj lik s kosom/kožom koju želiš zadržati) i klikni **Napravi lik**.
3. Pogledaj pregled, pa **Kopiraj u Star Citizen** i učitaj lik u character creatoru.

Način **views** (zadano) uspoređuje svaku fotografiju s glavama renderiranim pod istim kutom (knjižnica ima 9 kutova od −60° do +60°), samo u 2D. Na pravim SC glavama pogađa kut slike unutar ~3° i točan izvor za 11/12 dijelova lica; stari način *det* 8–11/12.

**Profil (neobavezno, 4. polje):** slika glave točno sa strane (90°) uz čistu pozadinu. Alat izreže obris (čelo, nos, usne, brada) i usporedi ga s obrisima svih glava iz igre gledanih sa strane; to pomaže čelu, nosu, ustima i čeljusti. Bočne slike pod 56° i više ne idu u prva tri polja – tamo detektor točaka izmišlja skrivenu polovicu lica.

**Brada:** ako osoba na slikama ima bradu, označi *Da* – alat onda manje vjeruje točkama čeljusti i brade (brada ih skriva) i oblik lica određuje ostatak lica.

**Boja očiju:** alat izmjeri šarenicu na najravnijoj slici i upiše boju u lik (`EyeColor`). Radi ako predložak već ima postavljenu boju očiju. Oblik obrva, stil brade i kose biraš u igri.

**Muško / žensko:** spol određuje predložak (u izborniku piše **M** ili **Ž**). Za svaki spol izgradi zasebnu knjižnicu glava s ćelavim predloškom tog spola.

Ako lice izgleda zrcaljeno, u *Naprednom* uključi **Zamijeni lijevo/desno**. *Glatkoća* drži dijelove lica bliže istim glavama (prirodnije, manje precizno).

## Provjera točnosti

Dvoklik na **`Provjera tocnosti.bat`** (nakon što su glave pripremljene): alat "fotografira" nasumične glave iz igre pod nasumičnim kutovima, a preko StarBreakera složi i nekoliko mješavina glava, pa izmjeri koliko ih način *views* i stari *det* točno pronađu. Rezultat je u `logs\selftest.txt`.

## Naredbeni redak

```
.venv\Scripts\python -m scfacematch build-library --template moj_lik.chf
.venv\Scripts\python -m scfacematch match --template moj_lik.chf --photos l.jpg s.jpg d.jpg --name "Pilot"
```

## Rješavanje problema

- **"unrecognized subcommand 'to-glb'"** – imaš staru verziju StarBreakera, vidi *StarBreaker s izvozom glava* gore.
- **"StarBreaker nije pronađen"** – klikni *Preuzmi StarBreaker* ili ga ručno preuzmi s [releases](https://github.com/diogotr7/StarBreaker/releases) i upiši putanju u *Postavke*.
- **"Na renderu glave nije pronađeno lice"** – izgradi knjižnicu s uključenim *Spremi debug slike* i pošalji slike iz `library/debug` zajedno sa zapisom.
- **Patch je promijenio format** – ažuriraj StarBreaker (*Preuzmi StarBreaker*) i ovaj alat.

## Za developere

```
pip install -r requirements.txt pytest scikit-image
pytest
```

Testovi rade bez igre: StarBreaker je simuliran, a "glave" su generirane iz MediaPipe kanonskog modela lica.

| Modul | Što radi |
|---|---|
| `chf.py` | čita i mijenja DNA blok u `.chf` (ostatak datoteke ostaje bajt-po-bajt isti) |
| `landmarks.py` | MediaPipe Face Mesh, 468 točaka |
| `geometry.py` | regije lica, poravnanje, spajanje više kutova |
| `render.py` | mali renderer (OpenCV), bez GPU-a |
| `heads.py` | izgradnja knjižnice glava preko StarBreakera |
| `fit.py` | traženje ≤4 glave po dijelu lica (NNLS na simpleksu) |
| `web.py` + `static/index.html` | web aplikacija (FastAPI + jedna stranica) |
| `views.py` | usporedba svake slike s glavama pod istim kutom |
| `colors.py` | boja očiju sa slike |
| `app.py` | staro sučelje (Gradio) |

## Zasluge

- Format `.chf` i izvoz glava: [StarBreaker](https://github.com/diogotr7/StarBreaker) (Diogo Trindade, MIT).
- Font: [Saira](https://fonts.google.com/specimen/Saira) (SIL Open Font License).
- Prepoznavanje lica: [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0).

Star Citizen® je zaštitni znak Cloud Imperium Rights LLC. Alat čita datoteke igre samo lokalno, za osobnu upotrebu.
