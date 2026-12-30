# Takım Patronu Oyunu: Teknik Spesifikasyon (web, localhost)

| Alan | Değer |
|---|---|
| Belge sürümü | 1.1 (2026-12-30): çoklu ajan düzeni |
| Hedef okuyucu | Projeyi birlikte uygulayacak yapay zekâ ajanları (bir koordinatör, birden çok uygulayıcı) ve proje sahibi |
| İlk hedef | Oyunun tek makinede, `localhost` üzerinde çalışması |
| Kapsam dışı | Hosting, yayınlama, kullanıcı hesabı, ödeme, Steam paketi |
| Durum | Kod yazılmadı. Bu belge uygulamanın başlangıç noktasıdır |

---

## 0. Ajanlar için çalışma kuralları

Bu bölüm bütün ajanlar için bağlayıcıdır. Rolünü ve dosya sınırlarını Bölüm 19'dan, iş paketini Bölüm 16'dan al.

**Ne okumalısın?** Herkes: Bölüm 0, 2, 4, 19 ve kendi iş paketi. Ek olarak:

| Rol | Oku |
|---|---|
| `KOORD` | Belgenin tamamı |
| `RACE` | 3, 5, 6, 15 |
| `API` | 5.3, 5.8, 13, 14, 15 |
| `WEB` | 6.2, 12, 13; portre için 11 |
| `CHAR` | 11, 12.5 |
| `WORLD` | 7, 8, 10 |
| `RIVAL` | 7, 8, 9, 10 |
| `QA` | 15, 16 ve denetlediği paketin bölümleri |

1. **`src/`, `config/`, `data/`, `app/`, `outputs/` ve `tests/` altında değişiklik yapma.** Bunlar araştırma modelidir. Oyun kodu `game/` ve `web/` altına yazılır. Oyun, `src` modüllerini içe aktarabilir.
2. **Yalnızca sana atanan iş paketini uygula** (Bölüm 16). Paketin bağımlılıkları birleşmeden başlama. Kilometre taşını yalnızca `KOORD` kapatır. `KAPI`, ona bağlı paketleri proje sahibi onaylayana kadar durdurur; bağlı olmayan paketler sürer.
3. **Etiketlere uy:**
   - `[KARAR]`: Proje sahibi istedi veya onayladı. Sormadan değiştirme.
   - `[VARSAYILAN]`: Bu belgenin önerisi. Uygula. Değiştirmek için gerekçe yaz ve sor.
   - `[AYAR]`: Denge sayısı. Koda gömme, `game/content/balance/<alan>.json` dosyasından oku.
   - `[DOĞRULANDI]`: Bu repoda çalıştırılarak denendi (2026-12-30).
4. **Gerçek F1 adı kullanma.** Takım, pilot, personel, pist, sponsor ve logo kurgusaldır. Gerçek adlar yalnızca `src` ve `data` içinde kalır, API cevabına veya arayüze sızmaz.
5. **Rastgelelik daima tohumludur.** `random`, `np.random.<fonksiyon>` ve `Math.random()` oyun mantığında yasaktır. Bkz. 5.8.
6. **Gelecek bilgisini sızdırma.** Oyuncunun henüz bilemeyeceği hiçbir değer (gelecek SC, gizli potansiyel, gerçek parça sonucu) API cevabında bulunmaz.
7. **Sayıyı açıklanabilir yap.** Oyuncuya gösterilen her toplam, bileşenlerinin listesiyle birlikte döner.
8. Bu belge ile kod çelişirse kodu incele ve farkı `KOORD`'a bildir. Belgeyi yalnızca `KOORD` günceller.
9. Kod, tanımlayıcılar ve kod yorumları İngilizce; arayüz metinleri i18n dosyalarından Türkçe (varsayılan) ve İngilizce.

---

## 1. Ürün özeti

Oyuncu kurgusal bir açık tekerlek serisinde takım patronudur. Yarışta pit duvarını, yarışlar arasında takımı yönetir.

**Ayırt edici özellik:** Her önemli karar yarış simülatörüyle yeniden oynatılır. Oyuncuya kararının **kalitesi** ile **şansı** ayrı ayrı gösterilir.

**Ana döngü:** yarış → para ve bilgi → yatırım → farklı davranan araç → yarış.

**Bir sistemin oyuna girme şartı:** Kararın etkisi pistte hissedilmeli ve oyuncu bir şeyden vazgeçmeli.

### 1.1 Karar tablosu

| # | Konu | Karar | Etiket |
|---|---|---|---|
| K1 | Başlangıç | Önce tek yarış, sonra takım yönetimi | `[KARAR]` |
| K2 | Platform | Önce web, `localhost`. Yayınlama en son | `[KARAR]` |
| K3 | Evren | Kurgusal, gerçeğin parodisi | `[KARAR]` |
| K4 | Parodi yöntemi | Her karakter 2-3 gerçek tipin karışımı; tek kişiyi işaret etmez | `[VARSAYILAN]` |
| K5 | Yarış görünümü | 2D kuşbakışı | `[KARAR]` |
| K6 | Karakter görünümü | 2D, tamamen prosedürel üretim | `[KARAR]` |
| K7 | Karakter tarzı | Grafik spor posteri / grafik roman | `[VARSAYILAN]` |
| K8 | Araba görünümü | Önce 2D. Garajda 3D isteğe bağlı ve en son | `[VARSAYILAN]` |
| K9 | Strateji | Bütün kararları oyuncu verir. Stratejist yalnızca önerir | `[KARAR]` |
| K10 | Cost cap | Gerçek kuralın iskeleti, sadeleştirilmiş muhasebe | `[KARAR]` |
| K11 | Parça etkisi | Tek eksene %100 değil; yan etkili dağılım | `[KARAR]` |
| K12 | Tasarım felsefesi | Çok yıllı, erken değişim cezalı | `[KARAR]` |
| K13 | Pit ekibi | Bütçe hem ortalamayı hem hatayı etkiler; hata asla 0 olmaz | `[KARAR]` |
| K14 | Ağırlık | Yaklaşık %60 pit duvarı, %40 yönetim | `[VARSAYILAN]` |
| K15 | Yarış süresi | 1x hızda 10-15 dakika | `[VARSAYILAN]` |
| K16 | Zorluk | Rakiplere gizli hız bonusu yok | `[VARSAYILAN]` |

### 1.2 Kapsam

**İçinde:** tek yarış, karar raporu, senaryolar, karakter üretici, 6 yarışlık mini sezon, rakip takım yöneticileri, çok sezonlu kariyer.

**Dışında:** hosting, çevrimiçi çok oyunculu, hesap sistemi, mobil uygulama, yağmur, gerçek lisans, ses/müzik üretimi, mod aracı. Yağmur ve mod desteği için arayüz bırakma; gerektiğinde eklenir.

### 1.3 Araştırmadan alınan dersler

Dört oyun incelendi: Football Manager, Motorsport Manager, F1 Manager, EA/Codemasters F1. Kaynaklar proje sahibinin tasarım belgesindedir: <https://claude.ai/artifact/K7xTUynpLepZhrTaR6LoCX>. Uygulamaya yansıyan sonuçlar:

- Rakip yapay zekâ türün en zayıf yanı. Rakipler oyuncuyla aynı kural, para ve belirsizlikle oynar (Bölüm 9).
- Tek doğru gelişim yolu oyunu birkaç sezonda bitirir. Denge otomatik testle korunur (Bölüm 10).
- Fazla tıklama ve anlaşılmayan ekran, menü oyununu öldürür (Bölüm 12).
- Geri dönüşü olmayan finans hatası oyuncuyu kaçırır. Kurtarma yolu her zaman vardır (8.9).

---

## 2. Terimler

| Terim | Anlam |
|---|---|
| Araştırma modeli | Repodaki mevcut `src/` kodu |
| Yarış çekirdeği | `game/race/`; araştırma modelini adım adım ve kancalarla çalıştıran katman |
| Kontrollü araç | Kararlarını oyuncunun verdiği araç |
| Çatal (fork) | Bir yarışın belirli bir andan kopyası; geleceği yeniden örneklenmiştir |
| Karar anı | Raporda değerlendirilen seçim noktası |
| Tavan payı | Cost cap'ten harcanan miktar (`cap`) |
| Nakit | Kasadaki para (`cash`) |
| ATR | Rüzgâr tüneli ve CFD test hakkı |
| SC / VSC | Güvenlik aracı / sanal güvenlik aracı |
| Set yaşı | Lastiğin tur cinsinden yaşı (`tyre_age`) |

---

## 3. Mevcut kod: bilinmesi gerekenler

### 3.1 Kullanılacak fonksiyonlar

| Konum | İsim | Görev |
|---|---|---|
| `src/race_simulator.py` | `build_setup(circuit_key)` | Monza 2024 için `RaceSetup` kurar. Yaklaşık 0,03 sn |
| | `RaceSetup` | Yarışın bütün parametreleri (dataclass) |
| | `start_race(setup, rng, forced_strategies, retirements, scenario_id, neutralisations)` | 1. tur öncesi `RaceRun` döner |
| | `lap_before_stops(run, lap)` | Turu koşar, `loss_factor` döner |
| | `run_stops(run, loss_factor)` | `{pilot: (hamur, set yaşı)}` döner |
| | `lap_after_stops(run, lap, loss_factor, stops)` | Pitleri ve zamanlamayı işler |
| | `race_result(run)` | Yarış sonucunu döner |
| | `copy_run(run)` | Yarışın bağımsız kopyası |
| | `resolve_traffic(...)`, `neutralised_laps(...)` | Trafik/geçiş ve SC turları |
| `src/safety_car.py` | `Neutralisation(kind, start_lap, laps)`, `sample_neutralisations`, `sample_duration` | SC/VSC dönemleri |
| `src/strategy.py` | `Stint(compound, laps, start_age)`, `validate_strategy` | Strateji ve kurallar |
| `src/strategy_generator.py` | `sc_stop_min_laps()` | SC'de pit için en az set yaşı. Değeri 7 |
| `src/driver_traits.py` | `error_draws`, `error_loss` | Pilot hataları |
| `src/pit_decision.py` | `load_model`, `with_max_stint_limits`, `choose_compound` | Rakiplerin pit modeli |
| `src/rival_response.py` | `respond`, `RivalRules`, `RivalMemory` | Oyuncuya tepki veren rakipler; ayrıca kendi tur döngüsünü kurma örneği |

### 3.2 Bir turun sırası

1. `lap_before_stops`: temiz hava temposu → tur gürültüsü → pilot hatası → SC çarpanı → trafik ve geçişler → zamanlama.
2. `run_stops`: pit kararları **turun sonunda** verilir.
3. `lap_after_stops`: pit kaybının giriş payı biten tura, kalanı sonraki tura eklenir.

### 3.3 Doğrulanan davranışlar `[DOĞRULANDI]`

| Deney | Sonuç |
|---|---|
| Kontrollü aracı tek stintle başlatıp piti dışarıdan vermek | `simulate_race` ile bütün araçlarda aynı toplam süre |
| `copy_run` ile alınan kopyaları bitirmek | Her kopya aynı sonucu verir, yani **kopya geleceği taşır** |
| Geleceği 5.7'deki gibi yeniden örneklemek | Sonuçlar dağılır, ana yarış etkilenmez |
| Süre: tam yarış | Yaklaşık 0,044 sn (4 çekirdekli bulut makinesinde ölçüldü) |
| Süre: tek tur | Yaklaşık 0,8 ms |
| Süre: 18. turdan sona bir çatal | Yaklaşık 0,027 sn |
| `pickle.dumps(run)` | Çalışır, yaklaşık 400 KB |
| `circuit_features.json` içindeki 24 pisti şablon alıp üç hamurlu yapay kurulum koşmak | 24'ü de çalıştı; araç başına 1,3-1,9 pit |
| `requirements.txt` + `fastapi` kurulumu | Çakışmasız (`fastapi 0.170.5`) |

### 3.4 Tuzaklar

- **`copy_run` tek başına tavsiye için kullanılamaz.** Gelecekteki SC, tur gürültüsü ve pit çekilişleri kopyada aynıdır. Stratejist geleceği bilmiş olur.
- **Tempo etkisi `deviation` üzerinden verilmez.** Model onu tur gürültüsü sayar. Tempo `driver_pace` değerine, yani beklenen hıza eklenmelidir; geçiş modeli hız farkını oradan okur.
- **`run.gain_context["driver_pace"]` bir önbellektir ve kopyalar arasında paylaşılır.** Kancayla değişen tempoyu buraya yazma.
- **`degradation_multiplier` özelliği yarışın ortalama set yaşına göre merkezlidir.** Ortalama etkisi sıfırdır. Aracın lastik üstünlüğü için 5.4'teki merkezsiz terimi kullan.
- **`tyre_age` tam sayıdır** ve model özelliklerinde kullanılır. Tempo aşınmasını ona ekleme, ayrı `wear_extra` tut.
- **SC toplam yarış süresini çok değiştirir** (çatallarda standart sapma yaklaşık 74 sn). Seçenekleri ham süreyle değil, aynı tohumlarda **eşleştirilmiş** pozisyon, puan ve süre farkıyla karşılaştır.
- **Tur motoru tur numarasına göre ilerler, saate göre değil.** Görselleştirme çözümü 12.4'te.
- **Monza hız modeli yalnızca MEDIUM ve HARD bilir.** SOFT için değer tasarlanmalıdır.
- **Modelde kaza ve mekanik arıza yoktur.** Yalnızca verilen `retirements` uygulanır.
- **Yarış modeli 2023-2024 DRS verisine dayanır.** Oyunun serisi DRS benzeri bir yardım kullanır; arayüzdeki adı "Geçiş Yardımı" olsun.

---

## 4. Mimari

### 4.1 Katmanlar

```
web/  (React)  --HTTP/JSON-->  game/api (FastAPI, 127.0.0.1)
                                  |
              +-------------------+-------------------+
              |                                       |
        game/world                               game/race
   para, parça, personel,   -- CarSpec,          yarış çekirdeği,
   rakip patronlar            DriverSpec,        tavsiye, rapor
                              CrewSpec -->            |
                                                 src/ (değişmez)
```

Kurallar:

- `game/world`, `src` modüllerini içe aktarmaz. Yarışla yalnızca `game/race/specs.py` veri sınıfları üzerinden konuşur.
- `game/race`, para ve personel bilmez.
- `game/api` oyun mantığı içermez; doğrulama ve dönüştürme yapar.
- `web/` sonuç hesaplamaz. Yalnızca gösterir ve komut gönderir.

### 4.2 Teknoloji

| Katman | Seçim | Gerekçe |
|---|---|---|
| Sunucu dili | Python 3.11 | CI ve mevcut model bu sürümde |
| API | FastAPI + Uvicorn | Pydantic ve Uvicorn zaten bağımlılık |
| Sayısal | NumPy (mevcut sürüm) | Model bunu kullanıyor |
| Kayıt | SQLite, standart `sqlite3` | Kurulum istemez |
| Paralel iş | `ProcessPoolExecutor` | Tavsiye ve rapor hesapları |
| Arayüz | React + TypeScript + Vite | Tablo ve panel ağırlıklı oyun |
| Arayüz durumu | Zustand (yerel), TanStack Query (sunucu) | İki durum türü ayrı kalır |
| Yönlendirme | React Router | |
| Yarış çizimi | SVG pist + Canvas araçlar | 20 araç için yeterli |
| Portreler | SVG, React bileşenleri | Ölçeklenir, renklendirilir |
| Stil | CSS Modules + CSS değişkenleri | Ek çatı gerekmez |
| API tipleri | `openapi-typescript` ile üretim | Elle tip yazılmaz |
| i18n | `i18next`, `react-i18next` | |
| Test | pytest, Vitest, Playwright | |
| 3D (W8) | `three`, `@react-three/fiber` | Yalnızca garajda, tembel yükleme |

Sürüm kuralı: Python paketleri `game/requirements.txt` içinde sabitlenir ve ilk satırı `-r ../requirements.txt` olur. JS sürümleri `package-lock.json` ile kilitlenir. `--force` veya `--legacy-peer-deps` kullanma.

Başlangıç sürümleri (npm, 2026-12-30): `react` ve `react-dom` 19.3, `vite` 8.4, `@vitejs/plugin-react` 6.4, `vitest` 5.1, `zustand` 5.1, `@tanstack/react-query` 5.109, `react-router` 8.5, `openapi-typescript` 7.13, `@playwright/test` 1.66, `eslint` 10. Python: `fastapi==0.170.5`. Node 22.12 veya üstü.

**TypeScript 5.9.3 kullan, 7.x kullanma.** `openapi-typescript` 7.13 yalnızca `^5.x`, `typescript-eslint` ise `<6.1` kabul eder.

**Neden Python'da kalıyoruz?** Model test edilmiş ve yeterince hızlı. TypeScript'e taşımak yaklaşık 2.300 satırlık yarış simülatörünü ve bağlı modülleri yeniden yazmak demektir. Bu karar yayınlama aşamasında yeniden ele alınır; şimdi taşıma hazırlığı yapma.

### 4.3 Dizin yapısı

```
game/
  __init__.py
  requirements.txt
  README.md                 # kurulum ve çalıştırma
  api/        main.py  routes_race.py  routes_save.py  routes_world.py  routes_characters.py  jobs.py
              schemas/ (common.py  race.py  world.py  characters.py)
  race/       specs.py  hooks.py  evaluate.py  rivals.py  setup_builder.py  core.py  tempo.py  pitcrew.py  incidents.py
              resample.py  advice.py  report.py  scenarios.py  session.py
  world/      state.py  season.py  car.py  parts.py  philosophy.py  engines.py  drivers.py
              staff.py  facilities.py  sponsors.py  finance.py  costcap.py  events.py
              principals.py  ai.py  market.py
  characters/ dna.py  names.py
  content/    balance/ (race.json  world.json  rival.json)  teams.json  circuits/*.json  scenarios.json  names/*.json
              sponsors.json  engines.json  events.json  calibration/monza_like.json
  store/      db.py  migrations.py
  tools/      export_calibration.py  balance_run.py  play_cli.py
  tests/      race/  api/  world/  rival/  characters/  contract/  fixtures/
web/
  index.html  package.json  vite.config.ts  tsconfig.json
  src/
    api/  (generated.ts, client.ts)
    app/  (router.tsx, theme.css)
    features/ race/  report/  dashboard/  development/  people/  finance/  facilities/  season/
    components/  portrait/  charts/  ui/
    i18n/  tr/  en/        # özellik başına bir dosya: race.json, finance.json ...
  e2e/
docs/game/TEKNIK_SPESIFIKASYON.md
```

### 4.4 Çalıştırma

Hedef komutlar (W0 sonunda çalışmalı). Proje sahibi Windows PowerShell de kullanabilir; bu yüzden kabuk betiğine bağımlı olma.

```bash
python -m pip install -r game/requirements.txt
python -m uvicorn game.api.main:app --host 127.0.0.1 --port 8000 --reload
```

```bash
cd web
npm install
npm run dev
```

- Arayüz: `http://localhost:5173`. Vite, `/api` isteklerini `GAME_API_URL` adresine (varsayılan `http://127.0.0.1:8000`) yönlendirir; CORS ayarı gerekmez.
- Sunucu yalnızca `127.0.0.1` dinler.
- Windows'ta süreçler `spawn` ile başlar: işçi fonksiyonları modül düzeyinde olmalı, havuz içe aktarma sırasında değil uygulama başlangıcında (`lifespan`) kurulmalı.

---

## 5. Yarış çekirdeği (`game/race`)

### 5.1 Girdi tipleri (`specs.py`)

```python
@dataclass(frozen=True)
class CarSpec:
    team_id: str
    pace_delta_s: float          # pist için hesaplanmış, düşük = hızlı
    wear_multiplier: float       # 1.0 = ortalama, 0.85-1.15
    attack: float                # logit, geçiş
    defence: float               # logit
    failure_per_race: float      # 0-1

@dataclass(frozen=True)
class DriverSpec:
    driver_id: str               # örn. "drv_0012"
    code: str                    # 3 harf, ekranda görünen
    team_id: str
    pace_delta_s: float
    traits: dict[str, float]     # src.driver_traits.NEUTRAL ile aynı anahtarlar
    form_s: float

@dataclass(frozen=True)
class CrewSpec:
    median_s: float
    std_s: float
    slow_prob: float
    big_error_prob: float

@dataclass(frozen=True)
class RaceEntry:
    car: CarSpec
    driver: DriverSpec
    crew: CrewSpec
    grid_position: int
    start_compound: str
    controlled: bool

@dataclass(frozen=True)
class RaceConfig:
    circuit_id: str
    entries: tuple[RaceEntry, ...]
    seed: int
    scenario_id: str | None = None
```

### 5.2 Kurulum (`setup_builder.py`)

`build_game_setup(config) -> RaceSetup` şu alanları doldurur:

| `RaceSetup` alanı | Kaynak |
|---|---|
| `circuit` | `content/circuits/<id>.json`. `pit_model_circuit` şablon gerçek pist adıdır ve yalnızca sunucuda kalır |
| `pace_model.driver_base_pace` | `base_lap_s + car.pace_delta_s + driver.pace_delta_s + driver.form_s` |
| `pace_model.compound_offset`, `degradation_rate` | Pist dosyası |
| `pace_model.total_laps`, yakıt alanları | Pist dosyası; `total_laps` `circuit` ile aynı olmalı |
| `pace_components` | `circuit_params(load_params(), template)` |
| `mean_tyre_life`, `start_model` | `content/calibration/monza_like.json` |
| `pit_model` | `with_max_stint_limits(load_model(), template)` + `restrict_compound_choice` |
| `grid`, `start_compounds`, `start_tyre_age` | `entries` |
| `driver_profiles` | `src/driver_profiles.py` biçiminde, `CarSpec` ve `DriverSpec` değerleriyle |
| `driver_scale` | `traits["consistency_multiplier"]` |
| `driver_traits` | `load_driver_traits` çıktısı biçiminde |
| `safety_car` | `circuit_sc_params(load_safety_car_model(), template)` |
| `race_life` | `None` (her yarış önselden çekilir) |

`tools/export_calibration.py`, `build_setup("monza")` sonucundan yukarıdaki kalibrasyon değerlerini dışa aktarır. Dosyaya `"provenance": "derived from OpenF1 / FastF1; non-commercial"` yaz (Bölüm 17).

### 5.3 Tur döngüsü ve oturum

```python
class RaceSession:
    def begin_lap(self) -> LapView          # turu koşar, rakip pitlerini belirler
    def submit(self, command: Command)      # tur kilitlenmeden önce
    def finish_lap(self) -> LapResult       # komutları ve pitleri uygular
    def result(self) -> RaceResult
```

`begin_lap` içinde:

1. `core.lap_before_stops_hooked(run, lap, hooks)` çalışır.
2. Rakip pitleri hemen `run_stops` ile belirlenir ve saklanır. Rakip, oyuncunun aynı turdaki kararını görmez.

`finish_lap` içinde oyuncunun pit komutları saklanan sözlüğe eklenir ve pitler uygulanır.

**Kontrollü aracın kurulumu:** `forced_strategies={driver: [Stint(start_compound, total_laps, start_age)]}`. Bu haliyle araç kendiliğinden pite girmez. Pit, `stops[driver] = (compound, 0)` ile verilir. `[DOĞRULANDI]`

**`lap_before_stops_hooked`:** `src.race_simulator.lap_before_stops` fonksiyonunun oyundaki uyarlamasıdır. Fark: `driver_pace` hesaplandıktan sonra, `raw_lap_time` çağrılmadan önce `pace[driver] += hooks.pace_delta(car, lap)` uygulanır. Kancalı değerler paylaşılan önbelleğe yazılmaz.

**Eşdeğerlik şartı:** Bütün kancalar nötrken ve pit dağılımı `src.pit_model.sample_pit_loss` iken oturum sonucu, aynı tohum ve planla `simulate_race` sonucuna **birebir eşit** olmalıdır. Bu test hiçbir zaman gevşetilmez.

### 5.4 Tempo kancası

Oyuncu her kontrollü araç için `PUSH`, `BALANCED` veya `SAVE` seçer. Emir sonraki turda geçerli olur.

Durum: `heat` (lastik ısısı) ve `wear_extra` (tur eşdeğeri ek aşınma). İkisi de pitte 0 olur.

```
pace_delta = g[tempo] + 0.07 * heat
           + deg_rate[compound] * wear_extra
           + (wear_multiplier - 1) * deg_rate[compound] * lap_tyre_age

tur bitince:
  PUSH:      wear_extra += 0.40;  heat = 0.85 * heat + 1
  BALANCED:                       heat = 0.70 * heat
  SAVE:      wear_extra -= 0.20;  heat = 0.40 * heat

g = {PUSH: -0.30, BALANCED: 0.0, SAVE: +0.30}   # sn/tur
```

- `lap_tyre_age`, `lap_tyre(car)[1]` değeridir. `wear_extra` en az `-0.25 * lap_tyre_age` olabilir.
- 1. turda ve SC/VSC altında tempo farkı 0'dır; ısı `SAVE` gibi düşer.
- `PUSH` pilot hatası olasılığını 1,5 ile, `SAVE` 0,8 ile çarpar.
- Bütün sayılar `[AYAR]`.

**Neden ısı var?** Isısız ilk denemede "önce koru, sonra bas" sabit kalıbı yarış başına 4,6-6,3 sn kazandırdı; bu, oyunu tek doğru cevaba kilitler. Yukarıdaki değerlerle, 30 yeşil yarış ve 24. tur tek pit üzerinde sabit kalıpların dengeli tempoya göre farkı (eksi = daha hızlı; hata çarpanı ve `wear_extra` alt sınırı deneye dahil değildi): `[DOĞRULANDI]`

| Kalıp | Fark |
|---|---|
| Hep bas | +14,1 sn |
| Hep koru | +7,4 sn |
| Önce koru, sonra bas | +0,1 sn |
| Pitten önceki 3 tur bas | −0,4 sn |
| Son 3 tur bas | −0,5 sn |
| İkisi birden | −0,9 sn |

Yani tempo ezber için değil, duruma göre kullanılmalı: geçiş, savunma, undercut, SC sonrası.

Denge testi: hiçbir sabit kalıp dengeli tempodan 1,5 sn'den fazla hızlı olmamalı.

**Rakiplerin temposu:** önündeki veya arkasındaki araç 1,2 sn içinde ve `heat < 1,5` ise `PUSH`; son 3 turda `PUSH`; önü boş ve set yaşı stint sınırının %80'ini geçtiyse `SAVE`; diğer durumda `BALANCED`.

### 5.5 Pit ekibi

```
stationary = max(1.8, Normal(median_s, std_s))
u < big_error_prob                     → stationary += Uniform(6, 15)
u < big_error_prob + slow_prob         → stationary += Uniform(1.6, 4.0)
loss = circuit.pit_loss_s + stationary - 2.5
```

| Seviye | median | std | slow_prob | big_error_prob |
|---|---|---|---|---|
| Düşük | 3,1 | 0,30 | 0,12 | 0,020 |
| Orta | 2,7 | 0,25 | 0,07 | 0,012 |
| Yüksek | 2,4 | 0,20 | 0,04 | 0,006 |

- Çekiliş, aracın `streams[driver].stop_rng(pit_stops + 1)` akışından yapılır.
- `loss_factor` (SC indirimi) `src` ile aynı şekilde bütün kayba uygulanır.
- Oyuncu duruş tarzı seçer: **Güvenli** (median +0,25; hata olasılıkları ×0,5), **Normal**, **Hızlı** (median −0,15; hata ×1,6).
- Hata olasılıklarının tabanı: `slow_prob ≥ 0,03`, `big_error_prob ≥ 0,003`. Hiçbir çarpan bunun altına indirmez `[KARAR K13]`.
- Aynı takımın iki aracı aynı turda pite girerse ikinci araç `max(0, 5.0 - aralarındaki fark)` sn bekler.

### 5.6 Kurallar ve olaylar

- Kuru yarışta en az iki farklı hamur. Uymayan araç yarış sonunda 30 sn ceza alır. Arayüz bunu son 10 turda sürekli hatırlatır.
- Kontrollü araç son turda pite giremez.
- Set yaşı, pistin `max_stint_laps` değerini aşınca her tur %4 lastik patlaması riski başlar ve tur başına 2 puan artar `[AYAR]`. Patlama: +25 sn ve zorunlu pit.
- **Mekanik arıza (W5):** her araç için yarış öncesi `failure_per_race` ile çekilir, tur düzgün dağılır. Sonucu API'ye yazma.
- **Kaza (W5):** SC modeli gerçek yarışlardaki kaza kaynaklı SC'leri zaten içerir. Çift saymamak için kaza ayrı SC doğurmaz; tersine, bir SC başladığında %60 olasılıkla o turda bir araç kaza yapar. Kazayı yapan araç, hata çarpanı ağırlıklı çekilir.

### 5.7 Geleceği yeniden örnekleme (`resample.py`)

`fork_future(run, lap, seed) -> RaceRun`. `lap`: bitmiş son tur. Adımlar `[DOĞRULANDI]`:

1. `q = copy_run(run)`; `rng = np.random.default_rng(seed)`. Oyun durumunu (`heat`, `wear_extra`, tempo) da kopyala.
2. **Tur gürültüsü:** geçmiş aynen kalır. `lap + 1` sonrası her araç için AR(1) devam eder: `x = phi * x + Normal(0, sd * sqrt(1 - phi²))`. Başlangıç, son turun gürültüsüdür. `phi = lap_autocorrelation`, `sd = lap_std * driver_scale`.
3. **Aşınma eğimi:** `degradation_slope`, `Normal(0, driver_slope_std * driver_scale)` ile yeniden çekilir. Gerçek değer oyuncuya görünmez.
4. **SC dönemleri:** başlamış dönemler kalır. Sürmekte olanın uzunluğu `sample_duration` ile, geçen süreden kısa olmayacak şekilde yeniden çekilir. Yeni dönemler `sample_neutralisations` ile çekilir; yalnızca `lap` sonrası ve süren dönemin `restart_lap` değerinden önce olmayanlar alınır.
5. `sc_rng`, `streams = car_streams(...)`, `traffic_rngs`, `errors = error_draws(...)`, `life_factor` yeniden kurulur. `traffic_rngs`, yeni `streams[*].traffic` nesnelerine işaret etmelidir.
6. Oyun katmanının gelecekteki arıza ve patlama çekilişleri de yenilenir.

Testler: ana yarış değişmez; farklı tohum farklı sonuç verir; aynı tohum aynı sonucu verir; ana yarışta gizli bir gelecek SC'si varken çatalların SC oranı önselden sapmaz.

Kısıt: 3. adımın deneyi eğimi sabit tutarak yapıldı; yeniden çekme uygulamada ayrıca test edilmelidir.

### 5.8 Tohum ve komut kaydı

- Kök: `np.random.SeedSequence([save_seed, DOMAIN, season, round, entity])`. `DOMAIN` sabit tam sayı listesidir (`RACE=1, ADVICE=2, REPORT=3, WORLD=4, CHARACTER=5, AI=6`).
- Yarış durumu veritabanına yazılmaz. `RaceConfig` ve komut listesi yazılır. Yükleme, yarışı baştan oynatarak yapılır (en fazla birkaç yüz ms).
- Komut: `{lap, driver_id, type, payload, client_command_id}`. Aynı `client_command_id` ikinci kez uygulanmaz.
- Tür: `PIT {compound, stop_style}`, `CANCEL_PIT`, `TEMPO {mode}`, `TEAM_ORDER {order}` (W5).

---

## 6. Stratejist ve karar raporu

### 6.1 Stratejist (`advice.py`)

Çalışma:

1. Aday planlar üretilir: şimdi pit (her geçerli hamur), planı sürdür, önümüzdeki 3-6 tur içinde pit, bir fazla pit.
2. Her plan **aynı çatal tohumlarında** oynatılır.
3. Beklenen puan, beklenen pozisyon ve referans plana göre eşleştirilmiş süre farkı hesaplanır.
4. En çok 3 öneri; kazanç, belirsizlik ve bir cümle gerekçe ile gösterilir.

Çatallarda oyuncunun geleceği için sabit politika: planlı pit turları; SC çağrı turunda kalan pit varsa ve set yaşı `sc_stop_min_laps()` değerine ulaştıysa pit öne alınır; tempo dengeli.

| Yetenek (1-100) | Çatal sayısı | Aday sayısı | Aşınma tahmini hatası (sd) | Gösterilen güven |
|---|---|---|---|---|
| 1-40 | 25 | 2 | %15 | Olduğundan dar |
| 41-70 | 75 | 3 | %8 | Biraz dar |
| 71-100 | 200 | 3 + B planı | %3 | Doğru |

- **Kişisel eğilim:** her stratejistin kalıcı bir sapması vardır (`early_stop_bias` ±4 tur, `sc_aggression`, `tyre_optimism`). Çatal kurulumundaki inanç değerlerine uygulanır, sonuç etiketi değiştirilmez. Oyuncu bunu zamanla fark edip hesaba katabilir.
- **Karne:** 6.2'deki rapor her önerinin gerçek değerini ölçer; "önerilerinin yüzde kaçı en iyi seçeneğin 1 sn yakınındaydı" gösterilir.
- **Süre:** Ölçülen değerle 3 plan × 200 çatal, 18. turdan tek işlemcide yaklaşık 16 sn; 4 işçiyle yaklaşık 4-5 sn beklenir. Bu yüzden iş arka planda yürür ve ara sonuç gösterilir. Süre bütçesi 1x hızda 5 sn; yetişmezse elindeki çatallarla cevap verir ve bunu belirtir.
- **Ön hesap:** boştaki işçiler "gelecek turda SC çıkarsa" durumunu hazırlar. Sonuç sunucuda kalır; SC çıkmadan gösterilmez.

### 6.2 Karar raporu (`report.py`)

**Karar anları:** oyuncunun her piti; her SC/VSC çağrı turu; doğrudan rakibin (25 sn içinde) piti; stratejistin "şimdi pit" önerip oyuncunun uymadığı tur. Yarış başına en çok 8; fazlası varsa olası kazancı büyük olanlar.

**Yöntem:**

1. Karar anındaki durumdan `N = 100` çatal açılır (tarafsız inanç; stratejist eğilimi yok).
2. Eylemler: şimdi pit (geçerli hamurlar) ve kal. Her eylem, en iyi devam planıyla değerlendirilir.
3. Devam planı tohumların ilk yarısında seçilir, değer **ikinci yarısında** ölçülür. Böylece en iyiyi seçmenin iyimserliği rapora girmez.
4. `kalite_kaybı = değer(en iyi eylem) − değer(seçilen eylem)`, eşleştirilmiş standart hatasıyla.
5. Fark 2 standart hatadan küçükse karar **"Yakın karar"** olur, oyuncu suçlanmaz.
6. `şans = gerçek sonuç − seçilen eylemin beklenen sonucu`.

**Etiketler:** Mükemmel (en iyi eylem veya fark < 0,5 sn), Yakın karar, Hata (0,5-5 sn), Büyük hata (> 5 sn).

**Genel not:** 100 üzerinden, kararların kalite kaybından. Yarış sonucu nota girmez.

**Süre:** 8 karar × 4 eylem × 100 çatal yaklaşık 90-100 sn işlemci. Her karar anından hemen sonra arka planda başlatılır; yarış sonunda 4 işçiyle çoğu hazır olur. Rapor kısmi sonuçla açılabilir.

### 6.3 Senaryolar

Monza benzeri pistte olağan yarış az karar içerir: araştırma modeline göre 15-20. tur SC kararı yaklaşık 23-29 sn (`docs/live_strategy.md`), rakip pitine cevap ise 0,5 sn'den az eder. İlk sürüm bu yüzden seçilmiş senaryolarla gelir:

| Kimlik | Durum | Hedef |
|---|---|---|
| `sc_early` | 10. turda SC | Tek pit sona yetmiyor; plan değiştir |
| `sc_window` | 18. turda SC | Hızlı karar |
| `tyre_cliff` | Aşınma beklenenden yüksek | İşareti fark et, iki pite dön |
| `from_the_back` | Hızlı araç, 17. sıradan başlama | Trafik ve farklı strateji |
| `late_defence` | 40. tur, eski lastikle P3 | Tempo ile savunma |
| `free_race` | Rastgele tohum | Serbest yarış |

SC, `neutralisations` ile zorlanır. Oyuncuya senaryonun olayı önceden söylenmez. `late_defence` için ilk 39 tur hazır komutlarla oynatılır.

---

## 7. Dünya durumu (`game/world`)

### 7.1 Kök model

```python
class CareerState(BaseModel):
    schema_version: int
    save_seed: int
    difficulty: Difficulty
    calendar: Calendar            # sezon, hafta, sıradaki yarış
    player_team_id: str
    teams: dict[str, Team]
    people: dict[str, Person]     # pilot, şef, stratejist, patron; hepsi tek tabloda
    engines: dict[str, EngineSupplier]
    regulations: Regulations
    market: Market
    inbox: list[InboxItem]
    history: list[SeasonRecord]
    hidden: HiddenState           # API'ye asla yazılmaz

class Team(BaseModel):
    id: str; name: str; colors: TeamColors; country: str
    car: CarState; philosophy: PhilosophyState; projects: list[Project]
    driver_ids: list[str]; staff: dict[Role, str]; headcount: dict[Dept, int]
    facilities: dict[FacilityType, Facility]
    engine_contract: EngineContract; sponsors: list[SponsorContract]
    ledger: list[LedgerEntry]; cash: float; reputation: float
    board: BoardState; principal_id: str
```

`HiddenState`: gerçek potansiyel, zirve yaşı, parçaların gerçek sonucu, kişilik ayrıntısı. API şemaları ayrı `*View` sınıflarıdır; dünya modeli doğrudan serileştirilmez.

### 7.2 Zaman

- Oyun haftalık ilerler. Yarış haftası dört adımdır: hazırlık → sıralama → yarış → sonuç.
- "Devam" düğmesi bir sonraki karara kadar ilerletir. Karar gerektirmeyen haftalar durmaz.
- Olay sırası sabittir: maaş ve gelirler → projeler → tesisler → gelişim → form ve moral → rakip kararları → olaylar → posta kutusu.

### 7.3 Sıralama turları

Ayrı oynanmaz. `kalifiye süresi = base + car + driver + form + Normal(0, 0.15)`; pilotun `one_lap` özelliği eklenir. Oyuncu iki ayar seçer: risk (hız kazancı / hata) ve başlangıç hamuru.

### 7.4 Başlangıç takımları

İsimler yer tutucudur ve proje sahibince değiştirilebilir. `pace_delta_s` Monza benzeri pistte, en hızlıya göre `[AYAR]`.

| Takım | Karakter | Araç farkı (sn) | Patron tipi |
|---|---|---|---|
| Vermiglio Corse | Büyük tarih, büyük baskı | 0,00 | Politikacı |
| Orchard Racing | Yükselen, düzenli ekip | 0,02 | Mühendis |
| Silverline GP | Kurumsal dev | 0,30 | Muhasebeci + Mühendis |
| Toro Notturno | Agresif, eski şampiyon | 0,45 | Kumarbaz |
| Verdant Motorsport | Zengin sahip, yeni tesis | 0,85 | İnşaatçı |
| Prairie Racing | Küçük kadro, verimli | 0,90 | Muhasebeci |
| Notte Junior Team | Genç pilot okulu | 1,00 | Kumarbaz + İnşaatçı |
| Grove & Hart | Köklü, parasız | 1,15 | İnşaatçı |
| Maison Azur | Kaotik yönetim | 1,45 | Politikacı + Kumarbaz |
| Rheinwerk | Geleceğe oynuyor | 1,85 | Mühendis + İnşaatçı |

Pilot farkı takım içinde genelde 0-0,4 sn'dir. Alan yayılımı mevcut modelin 2,2 sn'lik yayılımına benzer. Araç/pilot varyans payı hedefi yaklaşık %75/%25 `[VARSAYILAN]`.

---

## 8. Yönetim sistemleri

Para birimi milyon oyun dolarıdır (M). Bütün sayılar `[AYAR]`, aksi yazılmadıkça.

### 8.1 Araç eksenleri

Araç dört performans eksenine sahiptir: `straight`, `slow_corner`, `fast_corner`, `tyre`. Ayrıca `reliability` (0-100) vardır. Pist, dört eksene toplamı 1 olan ağırlık verir.

```
axis_diff      = car[axis] - grid_mean[axis]
pace_delta_s   = -0.004 * sum(w[a] * axis_diff[a] for a in straight, slow_corner, fast_corner)
wear_multiplier = clip(1 - 0.0012 * axis_diff[tyre], 0.85, 1.15)
attack  = clip(0.0015 * axis_diff[straight], -0.3, 0.3)
defence = clip(0.0015 * axis_diff[straight], -0.3, 0.3)
```

Başlangıç değerleri 7.4'teki farkları Monza benzeri pistte verecek şekilde çözülür. `tyre` ekseni süreye 5.4'teki aşınma terimiyle yansır; ayrıca `pace_delta_s` içine eklenmez.

### 8.2 Parça geliştirme

**Paket profilleri** (orta boy, tam olgun ekip, puan):

| Profil | straight | slow_corner | fast_corner | tyre | Toplam |
|---|---|---|---|---|---|
| Dengeli | +40 | +25 | +20 | +15 | 100 |
| Odaklı | +65 | +35 | +5 | −10 | 95 |
| Uç | +90 | +30 | −15 | −20 | 85 |

Tablo `straight` odaklı örnektir. Diğer odaklarda sütunlar yer değiştirir: ana, ikincil, nötr, bedel. Her odak için ikincil ve bedel ekseni `balance/world.json` içinde tanımlıdır.

**Kural:** uzmanlaşma arttıkça ana eksen büyür, toplam küçülür. İçerik testi bunu denetler.

Ağırlıkları 50/20/10/20 olan düzlük pistinde değerler 30 / 38 / 46; ağırlıkları 10/25/40/25 olan yere basma pistinde 22 / 15 / 6 olur.

**Proje maliyeti:**

| Boy | Etki çarpanı | Nakit = tavan | ATR birimi | Mühendis kapasitesi | Süre |
|---|---|---|---|---|---|
| Küçük | 0,5 | 1,5M | 8 | 10 | 3 hafta |
| Orta | 1,0 | 3,5M | 18 | 22 | 6 hafta |
| Büyük | 1,6 | 7,0M | 32 | 40 | 10 hafta |

**Sonuç:**

```
predicted = profile * size * dept_quality * philosophy_gain * exp(-axis_dev / 400)
actual    = predicted * Normal(correlation, sigma)       # negatif eksene de uygulanır
```

- `axis_dev`: bu kural döneminde o eksende kazanılan puan (azalan getiri).
- `dept_quality`: 0,75-1,20. `correlation`: 0,75-1,00 (tünel-pist uyumu). `sigma`: 0,10-0,30.
- Oyuncu `predicted` için %80 aralığı görür. Gerçek değer 2 yarış sonra netleşir: ilk yarışta geniş, ikincide dar tahmin.
- Oyuncu parçayı geri çekebilir veya "düzeltme" açabilir (maliyetin %30'u, 2 hafta, eksik kalan etkinin yarısını kurtarır).
- **Acele:** süre ×0,6, maliyet ×1,35, sigma ×1,4; ilk yarışta tek araca yeter. Hangi pilota verileceği oyuncunun kararıdır ve morali etkiler.

**ATR hakkı:** iki aylık dönem başına 100 birim × sıralama katsayısı. Lider %70, her sıra +5 puan, 10. %115. Sezonda iki kez güncellenir. Kullanılmayan hak yanar.

### 8.3 Tasarım felsefesi

Türler: `balanced`, `low_drag`, `high_downforce`, `tyre_friendly`, `mechanical_grip`. Komşuluk grafiği içerikte tanımlıdır; `balanced` herkese komşudur.

- Taahhüt 3 yıldır. `maturity` 0-100; aynı yönde ayda +4.
- `philosophy_gain = 0.85 + 0.30 * maturity / 100` (uyumlu ana eksen için; uyumsuz odakta 0,85).
- `sigma *= 1.25 - 0.5 * maturity / 100`.

| Karar | Olgunluk kaybı | Bedel |
|---|---|---|
| Aynı yönde yenileme | Yok | Yok |
| Komşu yön | %25 | 4M, 1 ay |
| Kökten değişim | %60 | 12M, 6 ay boyunca proje hızı −%25 |
| Büyük kural değişikliğinde dönüş | Kayıp yarıya iner | Aynı |

Tam sıfırlama yoktur; yanlış seçim acıtır ama kurtarılabilir.

### 8.4 Motor

| Anlaşma | Bedel (tavan dışı) | Uyarlama (tavan içi) | Süre | Not |
|---|---|---|---|---|
| Müşteri, güçlü | 17M | 6M | 2-3 yıl | Hazır güç, uyum düşük |
| Müşteri, ucuz | 11M | 4M | 1-3 yıl | Güç ve dayanıklılık düşük |
| Fabrika ortaklığı | 5M | 2M | 4-5 yıl | Tam uyum; üreticinin geleceğine bahis |
| Kendi motoru | Ayrı şirket | 1M | — | İlk sürümlerde yok |

- `EngineSupplier`: `power`, `reliability`, `cooling`, `weight`, `drivability`, `budget_cap` (130M), `development_rate`.
- Etki: `power` → `straight`; `cooling` ve `weight` → viraj eksenleri; `drivability` → `tyre`; `reliability` → arıza olasılığı.
- **Yakalama hakkı:** sezonda iki kez, en iyi motorun %2'den fazla gerisindeki üretici ek geliştirme payı alır.
- Fesih bedeli: kalan bedelin %60'ı.

### 8.5 Pilotlar

16 görünür özellik, 1-100:

| Grup | Özellikler | Zirve yaşı (ortalama ± sd) |
|---|---|---|
| Hız | `one_lap`, `race_pace`, `reflex`, `starts` | 27 ± 2 |
| Yarış zekâsı | `attack`, `defence`, `tyre_management`, `strategy_reading` | 32 ± 2 |
| Teknik | `feedback`, `adaptability`, `wet`, `clean_air_consistency` | 34 ± 2 |
| Zihin | `pressure`, `composure`, `team_play`, `professionalism` | Yaşa değil olaylara bağlı |

`wet` özelliği yağmur eklenene kadar gösterilmez.

**Yarışa dönüşüm.** `z = clip((stat - grid_mean) / 15, -2, 2)`:

| Hedef | Formül | Sınır |
|---|---|---|
| `pace_delta_s` | `-0.25 * z(race_pace)` | ±0,50 |
| `start_s` | `-0.2 * z(starts)` | ±0,4 |
| `degradation_multiplier` | `1 - 0.04 * z(tyre_management)` | 0,92-1,08 |
| `attack` | `0.075 * z(attack)` | ±0,15 |
| `defence` | `0.1 * z(defence)` | ±0,2 |
| `consistency_multiplier` | `1 - 0.05 * z(clean_air_consistency)` | 0,9-1,1 |
| `follow_loss_s` | `-0.015 * z(composure)` | ±0,03 |
| `error_multiplier` | `1 - 0.2 * z(pressure)` | 0,7-1,5 |
| `stint_length_multiplier` | `1 + 0.04 * z(tyre_management)` | 0,92-1,08 |

Sınırlar mevcut `config/driver_traits.json` aralıklarıdır.

**Gelişim (aylık, grup başına):**

```
yaş < zirve:  growth = 0.045 * (potential - current) * minutes * professionalism * facility * coach
yaş ≥ zirve:  decline = 0.05 * (yaş - zirve) ** 1.3  * (1.2 - 0.4 * professionalism01)
```

- Çarpanlar 0,6-1,3 aralığındadır. Aylık değişime küçük tohumlu gürültü eklenir.
- `potential` ve kişisel zirve yaşı gizlidir. Oyuncu gözlem kalitesine göre aralık görür ("74-86"). Aralık gerçek değeri %85 olasılıkla içerir.
- **Regen:** emeklilikler kadar genç üretilir. Yaş 16-20. Potansiyel dağılımı grid ortalamasını 20 sezonda ±3 puan içinde tutmalıdır.
- Emeklilik olasılığı 33 yaşından sonra düşüş, form ve sözleşme durumuna göre artar.

**Form:** `form = clip(0.7 * form + Normal(0, 0.30) + event, -1, 1)`; `form_s = -0.05 * form` sn/tur. 53 turda en fazla yaklaşık 2,7 sn.

**Moral** 0-100; sözler, sonuçlar, takım arkadaşı ve parça önceliği etkiler. Kişilik eksenleri: `ego`, `loyalty`, `pressure`, `team_play`.

### 8.6 Personel ve kadro

| Rol | Etki |
|---|---|
| Teknik direktör | Eşzamanlı proje sayısı, bölüm uyumu, felsefe olgunluğu. Ayrılırsa olgunluk −15 |
| Aero şefi | `straight`/`fast_corner` kalitesi, `correlation` |
| Şasi şefi | `slow_corner`/`tyre` kalitesi |
| Motor uyum şefi | Uyarlama maliyeti, soğutma, arıza |
| Üretim şefi | Süre, acele riski, yedek parça maliyeti |
| Sportif direktör | Pit ekibi antrenmanı ve yorgunluğu |
| Yarış stratejisti | Bölüm 6.1 |
| Gözlemci | Pilot aralıklarının genişliği |

**Kadro:** bölüm verimi `chief_factor * (headcount / reference) ** 0.6`. Her yeni kişi bir öncekinden az katkı yapar. Yükle birlikte yıllık kişi maliyeti 0,11M ve tavan içidir. İşten çıkarma: 4 aylık maaş, moral −, 3 ay bilgi kaybı (`dept_quality` −%5). Takım kadrosu 300-1.100 aralığında tutulur.

**Pit ekibi bütçesi:** yıllık 2M / 5M / 9M düşük / orta / yüksek seviyeye karşılık gelir; ara değerler doğrusal. Antrenman yoğunluğu hız kazandırır, yorgunluk biriktirir. Yorgunluk 0-100; hata olasılığı `1 + 0.6 * fatigue / 100` ile çarpılır.

### 8.7 Tesisler

Türler: `wind_tunnel`, `cfd`, `factory`, `simulator`, `pit_center`, `academy`. Seviye 1-10.

| İş | Nakit | Süre | Kapasite kaybı | Yıllık tavan yükü | Etki |
|---|---|---|---|---|---|
| Küçük iyileştirme (minor) | 5M | 2 ay | Yok | 0,625M | +0,5 seviye |
| Büyük yenileme (major) | 20M | 6 ay | %10 | 2,5M | +1 seviye |
| Baştan yapım (total renovation) | 60M | 14 ay | %30 | 7,5M | +2 seviye, üst sınır +2 |

- Tavan yükü 8 yıl doğrusal amortismandır ve tesis kullanıma girince başlar.
- Tesisin yaş sınırı vardır: başlangıçta en çok 6-8. minor/major üst sınırı aşamaz.
- Bakım yapılmazsa yılda −0,3 seviye. Bakım: seviye × 0,25M/yıl, tavan içi.
- Aynı tesiste aynı anda tek iş yürür.

### 8.8 Sponsorlar

| Tip (yan sponsor) | Garanti | En yüksek bonus | %20 hedef | %50 | %80 |
|---|---|---|---|---|---|
| Garantici | 10M | 1M | 10,2M | 10,5M | 10,8M |
| Dengeli | 6M | 6M | 7,2M | 9,0M | 10,8M |
| Performansçı | 3M | 13M | 5,6M | 9,5M | 13,4M |

- Her takım 1 ana ve en çok 5 yan sponsor taşır. Ana sponsor tutarları 40-90M.
- Garanti sezon başında, bonus hedef gerçekleşince ödenir. Nakit akışı bilinçli bir ikilemdir.
- Hedefler ölçülebilir olmalı: "6 yarışta ilk 10", "iki pilot da puan", "X pistinde podyum".
- Özel tipler: genç pilot isteyen, teknik ortak (nakit yerine ATR verimi veya parça), pilotla gelen, itibarı riskli.
- Teklif kalitesi itibar, son sonuçlar ve pilot popülerliğine bağlıdır.

### 8.9 Cost cap ve finans

**Oyun kuralı (Standart seviye):**

| Kalem | Tavan içinde mi? |
|---|---|
| Takım personeli (en pahalı 3 kişi hariç) | Evet |
| Parça geliştirme, üretim, yedek parça, kaza hasarı | Evet |
| Pit ekibi, yarış operasyonu, motor uyarlaması | Evet |
| Tesis amortismanı ve bakımı | Evet |
| Pilot maaşları | Hayır |
| En yüksek maaşlı 3 kişi (patron hariç) | Hayır |
| Pazarlama ve sponsor etkinlikleri | Hayır |
| Motor bedeli | Hayır |
| Tesis yatırım nakdi | Hayır (amortisman olarak girer) |

- Tavan: 24 yarışa kadar **215M**; fazladan her yarış +1,8M. Kısa takvimde `215 * yarış / 24`.
- `LedgerEntry {week, category, cash, cap, note, ref_id}`. Para ve tavan ayrı sütundur; hiçbir yerde tek sayıya indirgenmez.
- Arayüz üç değer gösterir: **harcanan, taahhüt edilen, kalan**.

**İhlal:** denetim ertesi sezonun 6. haftasında sonuçlanır.

| Aşım | Ceza |
|---|---|
| %0-2 (küçük) | 2-7M para cezası ve aşımla orantılı %1-10 ATR kesintisi, 12 ay |
| %2 ve üstü (büyük) | Zorunlu puan silme, 10-25M ceza, %15 ATR kesintisi |

Seviyeler: **Sade** (aşan harcama engellenir), **Standart** (yukarıdaki), **Gerçekçi** (enflasyon ve raporlama hatası da var).

Gerçek dünya dayanağı (yalnızca bilgi; web aramasından, resmî metin açılamadı): 2026 takım tavanı 215M dolar, pilotlar ve en pahalı üç kişi hariç, amortisman tavan içinde, büyük aşım eşiği %2, motor üreticisi tavanı 130M. Kod bu değerleri değil `balance/world.json` dosyasını okur.

**Finansal güvenlik:** nakit eksiye düşerse sırayla uyarı, pahalı kredi (Zor'da yok), yönetim müdahalesi (harcama kilidi). İflas ancak 8 hafta üst üste çözülmeyen eksi bakiyede olur.

**Başlangıç bütçe iskeleti** (tam sezon, orta sıra takım, M): gelir: ödül 105, ana sponsor 60, yan sponsorlar 45, sahip katkısı 20 → 230. Gider: tavan içi 175, pilotlar 18, üç yıldız personel 9, motor 17, pazarlama 6 → 225. Ödül payı 1. sıra 150M, 10. sıra 69M, doğrusal.

### 8.10 Olaylar

- Olaylar durumdan doğar: `trigger` (koşul) + `weight` + `cooldown`. Saf rastgele olay en çok %20.
- Her olay sebebini gösterir ve en az iki gerçek seçenek sunar.
- Aynı olay bir sezonda en çok 2 kez. Haftada en çok 1 olay.
- Biçim: `{id, trigger, participants, text_key, options: [{text_key, effects[], reveals}]}`. Etkiler sayısal ve kayıtlıdır; serbest kod içermez.
- İlk 12 olay: tek yeni parça kime, takım emrine uymama, tutulmayan söz, rakibin şefine teklifi, tünel arızası, sponsorun etkinlik isteği, genç pilotun sabırsızlığı, iki pilot çarpışması, basına sızan bilgi, pit ekibi yorgunluğu, motor ortağının vaadi, kural oylaması.

---

## 9. Rakip takımlar (`ai.py`, `principals.py`)

### 9.1 Adalet kuralları

1. Rakip aynı para, tavan, ATR ve belirsizlik kurallarına uyar. Aynı fonksiyonlardan geçer.
2. Gizli durumu okuyamaz. Kendi gözlem hatasıyla tahmin yapar.
3. Oyuncunun yarış planını, hazırladığı komutu veya parçasının tahminini göremez.
4. Hız bonusu yoktur.

Uygulama: `ai.py` yalnızca `TeamObservation` alır; `CareerState` veya `HiddenState` parametresi kabul etmez. Test, tip imzasını ve sızıntıyı denetler.

### 9.2 Karar döngüsü

```
observe → set_goal → generate_options → score → choose → remember

score = w_now * E[bu sezon puanı] + w_future * E[gelecek değer]
      - w_risk * std - w_cash * nakit baskısı - w_cap * tavan baskısı
      + style_bonus(option, personality)

choose: softmax(score / temperature)
```

- `goal`: `title`, `top5`, `survive`, `rebuild`.
- `temperature` zorluk seviyesine bağlıdır (akıllılık, hız değil).
- `memory`: son riskli kararların sonucu `w_risk` değerini en çok ±%30 kaydırır, bir sezonda söner.
- Karar sıklığı: geliştirme 2 haftada bir, personel ayda bir, tesis ve felsefe sezonda iki kez, yarış stratejisi her tur.

### 9.3 Kişilikler

Her patron iki tipin ağırlıklı karışımıdır.

| Alan | Kumarbaz | Muhasebeci | İnşaatçı | Politikacı | Mühendis |
|---|---|---|---|---|---|
| Yarış | Erken undercut, SC'de cesur | Güvenli tek pit | Ortalama | Rakibini markajlar | Veriye uyar |
| Parça | Uç paket | Dengeli, küçük | Gelecek yılın aracı | Kopyalar | Felsefeye sadık |
| Pilot | Yıldız ve genç yetenek | Fiyat/performans | Akademi | Ayartır | Teknik pilot |
| Personel | Sık değişim | Küçük kadro | Uzun sözleşme | Rakipten çalar | Teknik direktöre yatırır |
| Tesis | İhmal | Küçük iyileştirme | Baştan yapım | Vitrin | Tünel, simülatör |
| Sponsor | Performansçı | Garantici | Dengeli | Riskli itibar | Teknik ortak |
| Tavan | Sınırda | Pay bırakır | Amortismana harcar | Kural esnetmeye oy verir | Planlı |
| Zayıf nokta | Çöküş | Zirveye çıkamaz | Bugünü kaybeder | Düşman kazanır | Geç tepki |

Yarışta `src.rival_response.RivalRules` eşikleri kişilikten türetilir. Araştırmadaki "aggressive" ayarı (`cover −3`, `undercut −1`, `overcut −1`) Kumarbaz için üst sınırdır.

### 9.4 Uzun kayıtların bozulmaması

- Nakdi iki aylık giderinin üç katını aşan takım yatırım planı üretmek zorundadır.
- 32 yaş üstü pilotu olan takım yedek arar.
- İşe yarayan paket fikirleri 3-5 yarış sonra %30-50 oranında kopyalanabilir.
- Boşalan koltuğa en az iki takım talip olur.
- Hedefini iki sezon üst üste kaçıran patron kovulabilir; yeni patronun kişiliği farklı olur.

---

## 10. Zorluk ve denge

| Ayar | Kolay | Normal | Zor |
|---|---|---|---|
| Oyuncunun tahmin aralığı | ×0,7 | ×1 | ×1,3 |
| Rakip `temperature` | 1,6 | 1,0 | 0,6 |
| Yönetim sabrı (kötü sezon) | 3 | 2 | 1 |
| Cost cap seviyesi | Sade | Standart | Gerçekçi |
| Kredi | Ucuz | Pahalı | Yok |

Başlangıç takımı ikinci zorluk ayarıdır.

**Denge kuvvetleri:** ters sıralı ATR, azalan getiri, 4-5 yılda bir büyük kural değişikliği (kazançların %50-70'i silinir), kazandıkça artan maaş ve beklenti, personel ayartma.

**Otomatik denge testi** (`tools/balance_run.py`): oyuncusuz, arayüzsüz `S` kariyer × `Y` sezon. Çıktı CSV ve özet. Kabul ölçütleri `[AYAR]`:

- 20 sezonda en az 4 farklı şampiyon.
- Üst üste en çok 5 şampiyonluk (kariyerlerin %95'inde).
- Hiçbir felsefe, paket tipi veya patron tipi şampiyonlukların %35'ini geçmez.
- 20 sezonda en çok 2 iflas.
- Hiçbir takım 5 sezondan uzun süre tavanın %60'ının altında harcamaz.

Yarış simülasyonu 24 yarışlık sezonda yaklaşık 1-2 sn tutar; 20 kariyer × 20 sezon paralel koşulur. Test CI'da küçük, elle büyük boyutta çalışır.

---

## 11. Prosedürel karakterler

### 11.1 Tarz

Grafik spor posteri: kalın temiz kontur, düz renk, tek yönlü sert gölge, hafif abartılı oranlar, arkada takım rengi. Gerçekçilik, piksel ve karikatür kullanılmaz. Parodi; saç, aksesuar, duruş ve ifadeyle verilir.

Çalışma anında yapay zekâ görseli **üretilmez**. Portreler parçalardan çizilir.

### 11.2 DNA

```ts
interface FaceDNA {
  v: 1;
  seed: number;
  headShape: number; jaw: number; skinTone: number; ears: number; neck: number;
  eyes: number; brows: number; nose: number; mouth: number;
  hairStyle: number; hairColor: number; hairline: number;
  facialHair: number; glasses: number; mark: number;       // çil, yara izi; 0 = yok
  morph: { faceWidth: number; eyeSpacing: number; eyeSize: number;
           noseSize: number; mouthWidth: number; browAngle: number };  // -1..1
  ageing: { greyStart: number; balding: number; wrinkle: number };     // kişisel eğilim
}
```

`<Portrait dna age role expression teamColors size />`

- **Katman sırası:** arka plan → arka saç → boyun → kıyafet → kafa → kulak → yüz çizgileri → ağız → burun → göz → kaş → sakal → ön saç → gözlük → aksesuar → gölge.
- **Roller:** pilot (tulum, isteğe bağlı kask), mühendis (kulaklık), patron (ceket), gözlemci, sponsor temsilcisi.
- **İfadeler:** nötr, mutlu, kızgın, stresli, üzgün, kendinden emin. Yalnızca göz, kaş ve ağız değişir.
- **Yaş:** çizgi, ağarma, saç çizgisi ve sakal `age` ve `ageing` ile hesaplanır. Ayrı resim saklanmaz.
- En az içerik: 8 kafa, 12 göz, 10 burun, 10 ağız, 25 saç, 8 ten, 8 kaş, 8 sakal, 5 gözlük.

### 11.3 Kurallar

- DNA sunucuda (`characters/dna.py`), çizim istemcide yapılır. Aynı DNA her zaman aynı portreyi verir.
- Uyumsuz parça çiftleri `incompatible.json` içinde tutulur (ör. kask + kabarık saç).
- Aynı takımda ve aynı sezonun gridinde kategorik benzerlik %70'i aşarsa yeniden üret (en çok 20 deneme).
- Görünüş yetenek, kişilik veya ahlak hakkında ipucu vermez; DNA üretimi istatistikleri girdi almaz.
- Ten rengi ve yüz, milliyetten türetilmez. İsim havuzu ülkeye bağlıdır.
- Aile bağı (W7): çocuk DNA'sı ebeveynden alanların yaklaşık yarısını alır.
- Pilot emekli olup patron veya şef olursa `person_id` ve DNA korunur.
- Elle yazılmış parodi karakterler: 7 sabit DNA alanı ve en çok 2 özel parça. Araç numarası, ülke, kask, yüz ve hikâye birlikte tek bir gerçek kişiyi işaret etmemeli.
- İsim üretimi sonrası gerçek pilot adlarına karşı engelleme listesi kontrolü yapılır.

---

## 12. Arayüz

### 12.1 İlkeler

- Sık yapılan hiçbir iş ana ekrandan iki tıktan uzak değildir.
- Her değişen sayının üstünde "neden?" açıklaması vardır.
- Belirsizlik aralık olarak gösterilir; sahte kesinlik yok.
- Ana ekranda en çok 5 bekleyen karar.
- Yıkıcı veya pahalı işlem onay ister ve bedeli iki ayrı satırda gösterir: nakit, tavan.

### 12.2 Ekranlar

| Yol | Ekran | Taş |
|---|---|---|
| `/` | Başlangıç: senaryolar, kayıtlar | W2 |
| `/race/:id` | Yarış | W2 |
| `/race/:id/report` | Karar raporu | W3 |
| `/lab/characters` | Karakter üretici denemesi | W4 |
| `/career/:id` | Ana ekran: kararlar, nakit, tavan, sıradaki yarış | W5 |
| `/career/:id/development` | Araç, projeler, felsefe, ATR | W5 |
| `/career/:id/people` | Pilotlar, personel, pazar | W5 |
| `/career/:id/finance` | Defter, cost cap, sponsorlar | W5 |
| `/career/:id/facilities` | Tesisler | W7 |
| `/career/:id/season` | Takvim, puan durumu, rakip patronlar | W5-W6 |

### 12.3 Yarış ekranı

```
+--------------------------------------------------------------+
| Tur 18/53   YEŞİL / SC / VSC      hız: ⏸ 1x 2x 4x            |
+----------------+-----------------------------+---------------+
| Zamanlama      |  Kuşbakışı pist             | Pit duvarı    |
| P  Kod  Fark   |  araç noktaları             | Tempo         |
| hamur + yaş    |  pit yolu                   | Pit çağrısı   |
| pit sayısı     |                             | Stratejist    |
+----------------+-----------------------------+---------------+
| Stint çubukları (ilk 10 + oyuncu)  |  Telsiz / olay akışı    |
+--------------------------------------------------------------+
```

- Hedef çözünürlük 1366×768 ve üstü. Tablet ve telefon düzeni kapsam dışı.
- Otomatik duraklatma (ayarlanabilir): SC/VSC çağrısı, doğrudan rakibin piti, stratejistin acil önerisi.
- Pit çağrısı kilitlenene kadar iptal edilebilir. Kilide kalan süre görünür.
- Klavye: `Boşluk` duraklat, `1/2/3` hız, `Q/W/E` tempo, `P` pit paneli.
- Pit sonrası tahmini dönüş pozisyonu ve önündeki trafik gösterilir.

### 12.4 Animasyon

Tur motoru tur numarasıyla ilerler. Lider, sondaki araçtan yaklaşık bir tur önde olabilir. Çözüm:

1. **Referans saat** oyuncunun aracıdır (iki araçta öndeki). 1x hızda bir tur 15 sn gösterilir; 53 tur yaklaşık 13 dakika eder.
2. `begin_lap(n)` her araç için `start_time`, `end_time` ve o tur sonunda pite girip girmeyeceğini döndürür.
3. Aracın yeri: `s = speed_profile((t - start_time) / (end_time - start_time))`. `speed_profile`, pist dosyasındaki yavaş/hızlı bölümlerden gelen monoton eğridir.
4. Oyuncunun önündeki araçlar `n + 1` turuna geçtiğinde sunucuda veri henüz yoktur. İstemci önceki tur süresiyle **ileri tahmin** yapar; gerçek veri gelince 1,5 sn içinde yumuşak düzeltir. Pite giren araçta nominal pit kaybı kullanılır.
5. Oyuncunun aracı turun **%85**'ine gelince pit kararı kilitlenir, istemci `finish_lap` çağırır ve sıradaki `begin_lap` sonucunu alır.
6. SC afişi, oyuncunun aracı çağrı turunun %10'undayken açılır. Böylece çağrı turunda pit kararı verilebilir.
7. Geçişler, tur içindeki iki eğrinin kesiştiği yerde görünür. Görsel katman sonucu değiştirmez.
8. Tur bittiğinde ekrandaki sıra, sunucu sırasıyla aynı olmalıdır (test edilir).

### 12.5 Görsel dil

```css
:root {
  --bg: #0e1116; --surface: #171c24; --surface-2: #202733; --line: #303948;
  --text: #f2f4f8; --text-dim: #a3adbd;
  --accent: var(--team-primary); --good: #3ecf8e; --warn: #f5b83d; --bad: #f0616d;
  --soft: #e8414b; --medium: #f2c230; --hard: #e9edf2;
}
```

- Hamurlar renk **ve harf** ile gösterilir (S/M/H). Hiçbir bilgi yalnızca renkle verilmez.
- Metin kontrastı en az 4,5:1. `prefers-reduced-motion` desteklenir.
- Rakamlar `font-variant-numeric: tabular-nums`.
- Pist çizimleri özgündür; gerçek pist şekli kopyalanmaz.

### 12.6 Araba görselleri

İlk sürümlerde takım renginde 2D yan görünüş SVG kullanılır; parça bölgesi tıklanabilir. 3D garaj yalnızca W8'de, isteğe bağlı eklenir: tek temel model, ayrı ön kanat/arka kanat/taban/yan panel ağları, takım rengi malzemesi, 2D yedek görünüm. Hazır model alınacaksa önce parçalarının ayrı olduğu ve lisansının uygunluğu doğrulanır.

---

## 13. API

Temel yol `/api/v1`. JSON alanları `snake_case`. Süreler saniye, para M. Hata biçimi: `{"error": {"code": "...", "message": "...", "details": {}}}`.

| Yöntem | Yol | Görev | Taş |
|---|---|---|---|
| GET | `/health` | Durum | W0 |
| GET | `/scenarios` | Senaryo listesi | W2 |
| POST | `/races` | `{scenario_id, seed?, stops_plan?}` → yarış | W2 |
| GET | `/races/{id}` | Tam görünüm (yenileme sonrası) | W2 |
| POST | `/races/{id}/laps/{n}/begin` | `LapView`. Tekrarı aynı cevabı verir | W2 |
| POST | `/races/{id}/commands` | Komut ekle | W2 |
| POST | `/races/{id}/laps/{n}/finish` | `LapResult`. Tekrarı aynı cevabı verir | W2 |
| POST | `/races/{id}/advice` | İş başlatır → `job_id` | W3 |
| GET | `/jobs/{id}` | `pending/partial/done/failed` + sonuç | W3 |
| GET | `/races/{id}/report` | Rapor (kısmi olabilir) | W3 |
| POST | `/characters/preview` | `{seed, count, role}` → DNA listesi | W4 |
| POST/GET | `/careers`, `/careers/{id}` | Kariyer oluştur / oku | W5 |
| POST | `/careers/{id}/advance` | Sonraki karara ilerle | W5 |
| POST | `/careers/{id}/actions` | `{type, payload, expected_revision}` | W5 |

`expected_revision` uyuşmazsa `409` döner. Geç kalan pit komutu `409 lap_locked` döner.

**`LapView` örneği:**

```json
{
  "race_id": "r_01", "lap": 18, "total_laps": 53,
  "track_status": "SC", "neutral_lap": 1,
  "cars": [
    {"driver_id": "drv_0001", "code": "VEN", "team_id": "vermiglio",
     "position": 1, "start_time": 1462.11, "end_time": 1553.80,
     "gap_to_leader": 0.0, "interval": 0.0, "laps_down": 0,
     "compound": "MEDIUM", "tyre_age": 18, "pit_stops": 0,
     "will_pit": false, "status": "RUNNING"}
  ],
  "controlled": [
    {"driver_id": "drv_0001", "tempo": "BALANCED", "heat_level": "OK",
     "legal_compounds": ["HARD"], "two_compound_rule_met": false,
     "rejoin_estimate": {"position_low": 5, "position_high": 8}}
  ],
  "events": [{"type": "SC_CALLED", "at_progress": 0.10}]
}
```

`LapView` içinde **bulunmayacaklar:** SC süresi, gelecek turlar, tohum, gizli aşınma eğimi, arıza turu, `pit_model_circuit`, rakiplerin sonraki tur pit niyeti.

---

## 14. Kayıt

SQLite dosyası: `GAME_DB_PATH`, varsayılan `game/.data/game.db` (`.gitignore` içine eklenir).

```sql
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE careers(id TEXT PRIMARY KEY, name TEXT, revision INTEGER NOT NULL,
  schema_version INTEGER NOT NULL, state_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE races(id TEXT PRIMARY KEY, career_id TEXT, config_json TEXT NOT NULL,
  engine_version TEXT NOT NULL, status TEXT NOT NULL, result_json TEXT);
CREATE TABLE race_commands(race_id TEXT NOT NULL, seq INTEGER NOT NULL,
  client_command_id TEXT NOT NULL, command_json TEXT NOT NULL,
  PRIMARY KEY(race_id, seq), UNIQUE(race_id, client_command_id));
CREATE TABLE reports(race_id TEXT PRIMARY KEY, report_json TEXT NOT NULL);
```

- Kariyer her eylemden sonra tek işlemde (transaction) yazılır. Son 5 otomatik kayıt tutulur.
- `engine_version` değiştiyse yarım kalan yarış baştan oynatılamayabilir. Bu durumda oyuncuya yarışı yeniden başlatma önerilir; sessizce farklı sonuç üretme.
- Şema değişince `migrations.py` içinde sürümden sürüme fonksiyon yazılır.

---

## 15. Test ve performans

### 15.1 Zorunlu testler

| Alan | Test |
|---|---|
| Çekirdek | Kancalar nötrken `simulate_race` ile birebir eşit (en az 5 tohum: yeşil, SC, VSC, erken ve geç pit) |
| Tohum | Aynı config ve komutlarla yeniden oynatma aynı sonucu verir |
| Çatal | 5.7'deki dört test |
| Tempo | Sabit kalıplar 1,5 sn'den fazla kazandırmaz |
| Pit | En yüksek bütçe ve Güvenli duruşta bile hata olasılığı > 0 |
| Sızıntı | API şemalarında yasaklı alan yok; anlık görüntü testi |
| Gerçek ad | API cevapları ve `web/` içinde engelleme listesindeki adlar yok |
| Defter | `cash` ve `cap` toplamları her haftada yeniden hesaplanınca tutar |
| Parça | Uzmanlaşma arttıkça toplam azalır |
| Pilot | 20 sezonda grid yetenek ortalaması ±3 puan |
| Rakip | `ai.py` gizli duruma erişemez |
| Arayüz | Tur sonunda ekran sırası = sunucu sırası |
| Uçtan uca | Yarışı başlat, pite gir, bitir, raporu aç |

Çalıştırma: `python -m pytest game/tests`. Kök `pytest.ini` yalnızca `tests/` klasörünü toplar; mevcut test paketi etkilenmez. CI'a oyun için **ayrı** iş ekle; mevcut `tests.yml` işini değiştirme.

### 15.2 Performans bütçesi

| İşlem | Hedef |
|---|---|
| `begin` + `finish` | p95 < 50 ms |
| Yarışı yeniden oynatma | < 500 ms |
| Stratejist ilk sonucu | < 2 sn |
| Stratejist tam sonucu (4 işçi) | < 6 sn |
| Rapor (yarış bitince ek bekleme) | < 20 sn |
| Haftayı ilerletme | < 300 ms |
| Yarış ekranı | 60 fps |

İşçi sayısı `GAME_WORKERS`; verilmezse `max(1, cpu_count - 1)`, en çok 8. Yarış kapanınca bekleyen işler iptal edilir.

---

## 16. Yol haritası ve iş paketleri

Her taşın sonunda oyun çalışır durumdadır. Süre tahmini bilinçli olarak yoktur.

**Tabloları okuma:**
- Her satır tek ajanın tek dalda yaptığı bir iş paketidir. Kimlik `W2-B` biçimindedir.
- **Önce** sütunundaki paketler birleşmeden iş başlamaz. Bağımlılığı kalmayan paketler paralel yürür.
- `-S` paketi sözleşmedir: `KOORD` tipleri, şemaları ve örnek veriyi yazar, paralel iş ondan sonra açılır.
- `-Z` paketi birleştirmedir: parçalar birlikte çalıştırılır, taşın kabul ölçütleri denetlenir.
- Dosya yolları `game/` köküne göredir; arayüz yolları `web/src/` ile başlar. Her paket kendi testlerini de yazar.

### Taşların sırası

```
W0 ─┬─ W1 ── W2 ── W3 ── KAPI G1 ─┬─ W5 ── W6 ── KAPI G3 ── W7 ── W8
    └─ W4 (A-C) ── KAPI G2 ── W4-D ┘
```

W4-A, B ve C yarış koduna bağlı değildir; W1-W3 ile aynı anda yürüyebilir. W4-D, W3-Z'yi bekler. W5, hem G1 hem W4-D ister.

### W0: İskelet (tek ajan)

| Paket | Rol | İş | Önce |
|---|---|---|---|
| W0-A | `KOORD` | Dizinler, bağımlılıklar, `/health`, onu gösteren boş arayüz, npm komutları (`gen:api`, `lint`, `typecheck`, `test`), ortam değişkenleri, ayrı CI işi, biçim/lint, `game/README.md`, Bölüm 19'daki `docs/game/STATUS.md` | — |
| W0-Z | `QA` | Temiz klonda kurulum denemesi | W0-A |

Paralelleştirme: ortak dosyaların neredeyse tamamı burada doğar, bu yüzden bölünmez.

**Kabul:** temiz klonda 4.4'teki komutlar çalışır; mevcut testler değişmeden geçer; iki kopya farklı portlarda aynı anda açılır.

### W1: Yarış çekirdeği

| Paket | Rol | İş | Dosyalar | Önce |
|---|---|---|---|---|
| W1-S | `KOORD` | Veri sınıfları, kanca arayüzü, araç başına oyun durumu (`tempo`, `heat`, `wear_extra`), `RaceSession` imzası | `race/specs.py`, `race/hooks.py`, `content/balance/race.json` | W0-Z |
| W1-A | `RACE` | Kurulum, kalibrasyon dışa aktarımı, 1 kurgusal pist (Monza benzeri, 53 tur) | `race/setup_builder.py`, `tools/export_calibration.py`, `content/circuits/`, `content/calibration/` | W1-S |
| W1-B | `RACE` | Tempo, pit ekibi, hamur kuralı ve lastik patlaması; saf fonksiyonlar | `race/tempo.py`, `race/pitcrew.py`, `race/incidents.py` | W1-S |
| W1-C | `RACE` | Kancalı tur, oturum, komutlar, eşdeğerlik testi | `race/core.py`, `race/session.py` | W1-S |
| W1-D | `RACE` | Geleceği yeniden örnekleme ve dört çatal testi | `race/resample.py` | W1-S |
| W1-Z | `RACE` | Terminalde oynanan yarış; tempo denge, yeniden oynatma ve bütünleşme testleri | `tools/play_cli.py`, `tests/race/` | W1-A, B, C, D |

W1-C ve W1-D, W1-A'yı beklemez: `src.race_simulator.build_setup("monza")` ile geliştirilir.

**Kabul:** eşdeğerlik, yeniden oynatma, çatal ve tempo testleri geçer; terminalde yarış bitirilir.

### W2: Yarış ekranı

| Paket | Rol | İş | Dosyalar | Önce |
|---|---|---|---|---|
| W2-S | `KOORD` | Yarış şemaları, sahte cevap veren uçlar, örnek yarış verisi, arayüz yolları | `api/schemas/`, `tests/fixtures/`, `web/src/app/` | W1-Z |
| W2-A | `API` | Yarış uçları, SQLite, yeniden oynatarak yükleme | `api/routes_race.py`, `store/` | W2-S |
| W2-B | `WEB` | Pist, saat, animasyon, kilitlenme (12.4) | `web/src/features/race/track/` | W2-S |
| W2-C | `WEB` | Zamanlama, stint çubukları, pit ve tempo panelleri, olay akışı | `web/src/features/race/panels/` | W2-S |
| W2-D | `RACE` | Senaryo altyapısı, `free_race`, `sc_window` | `race/scenarios.py`, `content/scenarios.json` | W2-S |
| W2-Z | `QA` | Ekranı gerçek API ile birleştirme, uçtan uca test | `web/src/features/race/RacePage.tsx`, `web/e2e/` | W2-A, B, C, D |

W2-B ve W2-C birbirini içe aktarmaz; ortak durum W2-S'nin tanımladığı `web/src/features/race/store.ts` arayüzünden geçer.

**Kabul:** sayfa yenilense de yarış kaldığı yerden sürer; uçtan uca test geçer; 1x yarış 10-15 dakika.

### W3: Stratejist ve rapor

| Paket | Rol | İş | Dosyalar | Önce |
|---|---|---|---|---|
| W3-S | `KOORD` | Tavsiye, rapor ve iş şemaları, örnek veri, `evaluate` imzası | `api/schemas/`, `tests/fixtures/` | W2-Z |
| W3-A | `RACE` | Ortak çekirdek: planları aynı çatallarda oynatıp eşleştirilmiş fark hesaplama | `race/evaluate.py` | W3-S |
| W3-B | `RACE` | Stratejist, kişisel eğilim, ön hesap | `race/advice.py` | W3-A |
| W3-C | `RACE` | Karar anları, kalite/şans ayrımı, etiketler | `race/report.py` | W3-A |
| W3-D | `API` | Süreç havuzu, iş kuyruğu, iptal, uçlar | `api/jobs.py`, `api/routes_race.py` | W3-S |
| W3-E | `WEB` | Stratejist paneli ve rapor ekranı | `web/src/features/race/strategist/`, `web/src/features/report/` | W3-S |
| W3-F | `RACE` | Kalan dört senaryo | `race/scenarios.py`, `content/scenarios.json` | W3-S |
| W3-Z | `QA` | Birleştirme, performans ölçümü | `web/e2e/`, `tests/contract/` | W3-B, C, D, E, F |

**Kabul:** performans bütçesi tutar; `sc_window` senaryosunda SC'de kalmak "Büyük hata" çıkar; `free_race` içinde 1 tur erken/geç pit çoğunlukla "Yakın karar" çıkar.

> **KAPI G1: Eğlence testi.** Tek yarış yaklaşık 10 kişiye oynatılır. En az 6'sı kendiliğinden ikinci yarışı açmazsa yönetim sistemlerine geçilmez; W1-W3 iyileştirilir. Bu kapı beklenirken W5 paketleri "önden" başlatılmaz.

### W4: Karakterler

| Paket | Rol | İş | Dosyalar | Önce |
|---|---|---|---|---|
| W4-S | `KOORD` | `FaceDNA` şeması, parça kimlikleri, 20 örnek DNA | `api/schemas/characters.py`, `tests/fixtures/` | W0-Z |
| W4-A | `CHAR` | DNA ve isim üretimi, uyumsuzluk ve benzerlik kuralları, önizleme ucu | `characters/`, `content/names/`, `api/routes_characters.py` | W4-S |
| W4-B | `CHAR` | SVG parçalar, ifadeler, yaş, roller | `web/src/components/portrait/` | W4-S |
| W4-C | `WEB` | `/lab/characters`: tohum, yaş, rol, ifade, takım rengi | `web/src/features/lab/` | W4-A, B |
| W4-D | `WEB` | Yarış telsizinde ve raporda portre | `web/src/features/race/`, `web/src/features/report/` | G2, W3-Z |

W4-B bölünmez: bütün parçaları tek ajan çizer, yoksa çizgi tarzı tutmaz.

**Kabul:** 200 karakterlik sayfada bozuk birleşim yok; proje sahibi tarzı onaylar (**KAPI G2**, W4-C sonrası).

### W5: Mini sezon

| Paket | Rol | İş | Dosyalar | Önce |
|---|---|---|---|---|
| W5-S | `KOORD` | Dünya durumu, haftalık adım arayüzü, eylem ve `*View` şemaları, `TeamObservation`, örnek kariyer | `world/state.py`, `api/schemas/world.py`, `content/teams.json`, `content/balance/world.json` | G1, W4-D |
| W5-A | `WORLD` | Takvim, haftalık döngü, sıralama, puan, dünya → `RaceConfig` dönüşümü | `world/season.py` | W5-S |
| W5-B | `WORLD` | Araç eksenleri, parçalar, ATR, felsefe seçimi | `world/car.py`, `world/parts.py`, `world/philosophy.py` | W5-S |
| W5-C | `WORLD` | Defter, cost cap (Sade, Standart), yan sponsorlar | `world/finance.py`, `world/costcap.py`, `world/sponsors.py`, `content/sponsors.json` | W5-S |
| W5-D | `WORLD` | 20 pilot, form, moral, pit ekibi, stratejist işe alma, 6 olay | `world/drivers.py`, `world/staff.py`, `world/events.py`, `content/events.json` | W5-S |
| W5-E | `RACE` | 5 yeni kurgusal pist ve 3 hamur (W1'dekiyle toplam 6 pist), iki araç, çift pit, takım emri, arıza, kaza | `race/`, `content/circuits/` | W5-S |
| W5-F | `API` | Kariyer uçları, kayıt, `expected_revision` | `api/routes_world.py`, `store/` | W5-S |
| W5-G | `WEB` | Ana ekran, posta kutusu, sezon ekranı | `web/src/features/dashboard/`, `season/` | W5-S |
| W5-H | `WEB` | Geliştirme, finans ve kişiler ekranları | `web/src/features/development/`, `finance/`, `people/` | W5-S |
| W5-I | `RIVAL` | Basit kural tabanlı rakip yönetimi | `world/ai.py` | W5-B, C, D |
| W5-Z | `QA` | Tam sezon, defter ve sızıntı testleri | `tests/contract/`, `web/e2e/` | W5-A, E, F, G, H, I |

Bütçeler yarış sayısına orantılanır. Dünya modülleri birbirinin iç fonksiyonunu çağırmaz; haftalık adımlar `CareerState` üzerinden konuşur ve 7.2'deki sırayla çalışır.

**Kabul:** sezon baştan sona oynanır; aynı tohumda dengeli ve düzlük odaklı geliştirme farklı pistlerde farklı sonuç verir; defter testi geçer.

### W6: Rakip patronlar ve denge

| Paket | Rol | İş | Dosyalar | Önce |
|---|---|---|---|---|
| W6-S | `KOORD` | Kişilik, hedef, seçenek, motor ve pazar şemaları | `world/state.py`, `api/schemas/world.py` | W5-Z |
| W6-A | `RIVAL` | Kişilik, hedef, puanlama, hafıza, zorluk seviyeleri | `world/principals.py`, `world/ai.py`, `content/balance/rival.json` | W6-S |
| W6-B | `RACE` | Kişilikten `RivalRules` türetme ve rakip temposu | `race/rivals.py` | W6-S |
| W6-C | `WORLD` | Personel rolleri, motor anlaşmaları, transfer pazarı | `world/staff.py`, `world/engines.py`, `world/market.py`, `content/engines.json` | W6-S |
| W6-D | `RIVAL` | Paralel denge koşusu ve ölçütleri | `tools/balance_run.py` | W6-S |
| W6-E | `WEB` | Rakip patronlar, pazar, motor ve personel ekranları | `web/src/features/season/`, `people/`, `development/` | W6-S |
| W6-Z | `RIVAL` | Bütün parçalarla denge ayarı; tek ajan, yalnızca sayı değiştirir | `content/balance/` | W6-A, B, C, D, E |

**Kabul:** Bölüm 10 ölçütleri geçer; oyuncu patronların tarzını isim görmeden ayırt edebilir (**KAPI G3**).

### W7: Kariyer

| Paket | Rol | İş | Dosyalar | Önce |
|---|---|---|---|---|
| W7-S | `KOORD` | Çok sezonlu durum, şema geçişi, kural dönemi şeması | `world/state.py`, `store/migrations.py`, `api/schemas/world.py` | G3 |
| W7-A | `WORLD` | Yaşlanma, gelişim, regen, emeklilik, yeni rol | `world/drivers.py`, `world/market.py` | W7-S |
| W7-B | `WORLD` | Tesisler, amortisman, denetim cezaları, Gerçekçi cost cap | `world/facilities.py`, `world/finance.py`, `world/costcap.py` | W7-S |
| W7-C | `WORLD` | 3 yıllık felsefe, büyük kural değişikliği, kural oylaması, 24 yarışlık takvim, yönetim beklentisi, kovulma ve yeni takım | `world/philosophy.py`, `world/season.py` | W7-S |
| W7-D | `WORLD` | Kalan olaylar | `world/events.py`, `content/events.json` | W7-S |
| W7-E | `CHAR` | Aile bağı, yaşlanan portre | `characters/`, `web/src/components/portrait/` | W7-S |
| W7-F | `RACE` | Takvimin kalan pistleri | `content/circuits/` | W7-S |
| W7-G | `WEB` | Tesisler ve çok sezonlu ekranlar | `web/src/features/facilities/`, `season/`, `dashboard/` | W7-S |
| W7-Z | `RIVAL` | 20 sezonluk koşu, yeniden denge | `content/balance/` | W7-A … G |

**Kabul:** 20 sezonluk otomatik koşu hatasız biter; denge ve yetenek ortalaması testleri geçer.

### W8: Cila

| Paket | Rol | İş | Önce |
|---|---|---|---|
| W8-A | `WEB` | Öğretici ve kısayollar | W7-Z |
| W8-B | `API` | Sunucu performans turu | W7-Z |
| W8-C | `WEB` | İsteğe bağlı 3D garaj (`web/src/features/garage/`), proje sahibi isterse | W7-Z |
| W8-D | `WEB` | İngilizce metin, erişilebilirlik, arayüz performansı | W8-A, C |
| W8-Z | `QA` | Temiz kurulum ve tam oyun turu | W8-A … D |

**Kabul:** yeni oyuncu yardım almadan ilk yarışı bitirir.

Yayınlama, Steam ve çekirdeğin başka dile taşınması W8 sonrasında ayrı bir belgede ele alınır.

---

## 17. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| **Veri lisansı:** OpenF1 verisi ticari olmayan kullanım içindir; `config/` katsayılarının çoğu bu veriden türedi | Ücretli sürüm engellenir | Oyun katsayıları `game/content` içinde ve `provenance` alanıyla tutulur; satıştan önce izin alınır veya bağımsız değerlerle değiştirilir |
| **Parodi:** isim değiştirmek tek başına güvence değildir | Hak talebi | 11.3 kuralları, engelleme listesi, satıştan önce hukukçu görüşü |
| Olağan yarışta az karar | Sıkıcı yarış | Senaryolar, tempo, farklı pistler, G1 kapısı |
| Tek baskın strateji | Tekrar | Tempo ve denge testleri |
| Kapsam büyümesi | Bitmeyen proje | Taş ve kapı düzeni |
| Paralel ajanlar aynı dosyayı veya farklı varsayımı kullanır | Çakışma, uyumsuz parçalar | Önce sözleşme, dosya sahipliği, tek koordinatör (Bölüm 19) |
| `src` değişince oyun bozulur | Kayıtlar tutmaz | Eşdeğerlik testi ve `engine_version` |
| Tavsiye yavaş kalır | Akış bozulur | Kısmi sonuç, ön hesap, süre bütçesi |

---

## 18. Açık sorular

Cevap gelene kadar varsayılanı uygula.

| Soru | Varsayılan | En geç |
|---|---|---|
| Garajda 3D araba olacak mı? | Önce 2D, W8'de değerlendir | W8 |
| Takım ve karakter isimleri kesin mi? | 7.4 yer tutucuları | W4 |
| Senaryoda oyuncu kaç araç yönetir? | Tek yarışta 1, sezonda 2 | W5 |
| Kovulan oyuncu devam eder mi? | Evet, daha küçük takımdan teklif alır | W7 |
| Kendi takımını kurma olacak mı? | W7 sonrasında | W7 |

---

## 19. Çoklu ajan çalışma düzeni

Bu bölüm belirli bir araca bağlı değildir; ajanlar alt ajan, ayrı oturum veya ayrı makine olabilir.

### 19.1 Roller

Rol bir kişi değil, sorumluluk alanıdır. Aynı ajan farklı zamanlarda farklı rol alabilir, aynı rolde birden çok ajan çalışabilir.

| Rol | Sorumluluk |
|---|---|
| `KOORD` | Sözleşmeler, ortak dosyalar, iş dağıtımı, birleştirme, bu belge. **Aynı anda yalnızca bir tane** |
| `RACE` | Yarış çekirdeği, tavsiye, rapor, pistler |
| `API` | Uçlar, kayıt, arka plan işleri |
| `WEB` | Ekranlar |
| `CHAR` | Karakter üretimi ve portre çizimi |
| `WORLD` | Yönetim sistemleri |
| `RIVAL` | Rakip patronlar, denge |
| `QA` | Birleştirme testleri ve bağımsız inceleme. Kendi yazdığı paketi incelemez |

Önerilen üst sınır: aynı anda **4 uygulayıcı**. Fazlası `KOORD`'un inceleme hızını aşar.

### 19.2 Dosya sahipliği

Bir dosyayı aynı anda yalnızca bir paket değiştirir. Paketin **Dosyalar** sütunu yazma iznidir; listede olmayan dosya salt okunurdur. Pakete ait testler (`game/tests/<alan>/test_<modül>.py`) ve kendi özelliğinin i18n dosyaları izne dahildir. Bir satır klasör veriyorsa ve aynı anda açık başka paket o klasörde tek dosya belirtiyorsa, dosya onu belirten pakete aittir.

**Yalnızca `KOORD` değiştirir:**

- `game/race/specs.py`, `game/race/hooks.py`, `game/world/state.py`, `game/api/schemas/`, `game/api/main.py`
- `game/requirements.txt`, `web/package.json`, `web/package-lock.json`, `web/vite.config.ts`, `web/tsconfig.json`
- `web/src/api/generated.ts` (yalnızca `npm run gen:api` ile), `web/src/app/`, `web/src/components/ui/`
- `game/tests/fixtures/`, CI dosyaları, `.gitignore`, `docs/game/`

Denge dosyaları istisnadır: uygulayıcı yalnızca **kendi modülünün anahtarını** ekleyebilir (`balance/race.json` → `"tempo": {...}`). `-Z` ayar paketleri açıkken başka kimse bu dosyalara dokunmaz.

### 19.3 Önce sözleşme

1. `-S` paketi tipleri, şemaları, fonksiyon imzalarını ve örnek JSON'ları yazar. Gövdeler `NotImplementedError` verir veya örnek veri döner.
2. Sunucu ve arayüz **aynı** örnek dosyaları kullanır. Sunucu testi, gerçek cevabın şemaya uyduğunu; arayüz testi, örnek veriyle ekranın çizildiğini doğrular.
3. Uygulayıcı sözleşmenin yetmediğini görürse kendisi değiştirmez. `KOORD`'a şunu yazar: neyi, neden, hangi paketleri etkiler.
4. `KOORD` değişikliği ayrı commit olarak birleştirir, etkilenen açık paketlere haber verir. Onlar dallarını güncellemeden devam etmez.

### 19.4 Dal ve çalışma alanı

- Entegrasyon dalı: `game/integration` `[VARSAYILAN]`. Proje sahibi veya çalışma ortamı başka dal belirlediyse o geçerlidir. `main` dalına yalnızca proje sahibinin onayıyla birleşir.
- Her paket kendi dalında (`game/w2-b`) ve **kendi `git worktree` klasöründe** yürür. İki ajan aynı çalışma klasörünü paylaşmaz.
- Paket dalını entegrasyon dalına yalnızca `KOORD` birleştirir. Kimse başkasının dalına gönderim yapmaz, geçmişi yeniden yazmaz.

```bash
git worktree add ../f1-w2-b -b game/w2-b game/integration
```

Aynı makinede çakışmamak için `KOORD` her pakete bir `n` numarası (1, 2, 3 ...) verir:

| Ayar | Değer |
|---|---|
| Sunucu portu | `8000 + n` |
| Arayüz portu | `5173 + n` |
| `GAME_API_URL` | `http://127.0.0.1:<8000 + n>` |
| `GAME_DB_PATH` | Kendi worktree klasöründe |
| `GAME_WORKERS` | Paralel çalışırken 1 |

Performans ölçümü ve uzun denge koşusu tek başına yapılır; başka ajan işlemci kullanırken alınan süre geçersizdir. Ajan yalnızca kendi başlattığı süreçleri kapatır.

### 19.5 Paketin yaşam döngüsü

```
BEKLIYOR → HAZIR → ATANDI → INCELEMEDE → BIRLESTI
                      ↘ ENGELLI ↗
```

Durum `docs/game/STATUS.md` içinde tutulur ve yalnızca `KOORD` yazar: paket, durum, ajan, dal, `n`, not. Yeni bir koordinatör, işi bu dosya ve git geçmişiyle devralabilmelidir.

**Görev metni** (`KOORD` → uygulayıcı). Uygulayıcı önceki konuşmaları bilmez; metin tek başına yeterli olmalıdır:

```
Paket: W2-B   Rol: WEB   Dal: game/w2-b   n: 2
Oku: docs/game/TEKNIK_SPESIFIKASYON.md bölüm 0, 2, 4, 12, 13, 19 ve W2
Amaç: <tek cümle>
Yazabileceğin dosyalar: <liste>
Sözleşmeler: <tip/şema/örnek dosya yolları>
Bitti sayılması için: <ölçütler ve çalıştırılacak komutlar>
Bu pakette yapma: <komşu paketlerin işi>
```

**Teslim metni** (uygulayıcı → `KOORD`):

```
Paket: W2-B   Son commit: <hash>
Yapılan: <en çok 5 madde>
Çalıştırılan komutlar ve sonuçları: <gerçek çıktı özeti>
Yapılmayan / doğrulanmayan: <açıkça>
Sözleşme isteği veya belgeyle çelişki: <varsa>
```

### 19.6 Bitti tanımı

Paket şu durumda `INCELEMEDE` olur:

1. İzin verilen dosyaların dışında değişiklik yok (`git diff --name-only <entegrasyon>...HEAD`).
2. Paketin kendi testleri ve `python -m pytest game/tests` geçiyor; arayüz paketinde `npm run lint`, `npm run typecheck` ve `npm run test` da geçiyor.
3. Teslim metni yazıldı; geçmeyen test varsa çıktısıyla belirtildi.

`KOORD` veya `QA` komutları **kendisi yeniden çalıştırır**, farkı okur, sonra birleştirir. "Geçti" beyanı tek başına yeterli değildir. Her birleştirmeden sonra bütün oyun testleri entegrasyon dalında koşulur; bozulursa yeni birleştirme durur ve önce o düzeltilir.

### 19.7 Takılma ve anlaşmazlık

- Aynı hatada üç farklı deneme sonuç vermediyse dur, `ENGELLI` bildir: denenenler, çıktı, tahmin.
- Testi gevşetme, atlama veya silme. Test yanlışsa `KOORD`'a gerekçesiyle bildir.
- İki paket çelişirse karar sırası: `[KARAR]` → sözleşme → bu belge → `KOORD`. `[KARAR]` değişecekse proje sahibine sorulur.
- Paket beklenenden büyük çıkarsa kendin bölme; `KOORD` yeni kimlik açar (`W2-B2`).

### 19.8 Tek ajanla çalışma

Paralel ajan yoksa aynı paketler tablo sırasıyla tek tek yapılır. Sözleşme, sahiplik ve bitti tanımı aynı kalır; `QA` incelemesi yeni bir bağlamda yapılır.

---

## 20. İlk görev

1. `KOORD` atanır. Belgenin tamamını, `README.md`, `src/race_simulator.py` (yaklaşık 1480-1880. satırlar), `src/live_strategy.py` ve `src/rival_response.py` dosyalarını okur.
2. W0-A'yı tek başına uygular. Bu aşamada başka ajan başlatılmaz.
3. W0-Z geçince W1-S ve W4-S sözleşmelerini yazar.
4. İlk paralel dalgayı açar: **W1-A, W1-B, W1-C, W1-D**. Yer açıldıkça W4-A ve W4-B başlar.
