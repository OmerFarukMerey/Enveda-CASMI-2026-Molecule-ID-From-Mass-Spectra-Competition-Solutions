<!-- index: Turkish continuation plan of 2026-10-29 (final-selection question set aside): what the public notebooks and forum measured (0.465 -> 0.477 steps, failed changes, validation lessons), where the remaining points are (PubChem channel, rank-1 decision, ICEBERG atlas), lever order with spikes and kill rules, local harness rules, week plan to 12-07 -->
# Devam planı, 2026-10-29

> **Karar (10-29 akşam, İlker): temiz yol bırakıldı, hedef yalnızca skor.** Taban public 0.477 soyu. `temiz-zincir-plan-2026-10-29-tr.md` ve r7 bu karar için geçerli değil.
>
> Taban referansları:
> - `busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way`, scriptVersionId 363393113, public 0.477
> - karşılaştırma: `heliosli/happy-to-make-the-dataset-public-if-it-helps`, sv 363125588, 0.478 (özel dataset bağlıyor)
>
> Ortak girdiler: `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`, `casmi26-pubchem-popularity-prior`, `casmi26-natural-product-panel-benchmark`, `casmi26-natural-product-knowledge-table`, `casmi26-fold-safe-fpnet`, `sanpier/casmi-spectrum-model-v1`, `sanpier/catalogue-experiment-saner`.
>
> Çekmek için: `kaggle kernels pull -p submissions/pub-busy477 -m busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way`

Final seçim konusu bu belgenin dışında. Burada yalnızca şu var: 6 hafta içinde skoru ne yükseltir, hangi sırayla, nasıl ölçeriz.
Dayanak Kaggle'da bugün okunan notebook'lar ve discussion'lar. Kurallar ve LB taraması için bkz. `temiz-zincir-plan-2026-10-29-tr.md`.
Kaldıraçlardaki "temiz zincire taşınır" notları artık yalnızca bilgi amaçlı.

İşaretler: **[V]** okundu ya da ölçüldü (kaynak adı verildi). **[I]** çıkarım.

## 1. Sahada ölçülmüş olanlar

### 1.1 Public zincirin adımları (her biri gizli test submission'ı)

| Değişiklik | Public | Kaynak |
|---|---|---|
| PubChem-only adayları çıkarmak | 0.464 → **0.409** | dmitriigluzdov veri notebook'u §5 [V] |
| GLACIER proxy'leri ([M+H]+ olmayanlar için) + joint ICEBERG/GLACIER | 0.456 → 0.464 | aynı, v16 [V] |
| Aday odaklı PubChem promosyonu (kararı öne çıkan adayın kendi skorlarıyla vermek) | 0.464 → 0.465 | sanpier [V] |
| sanpier'in nöral skorlayıcısı, RRF 0.25 | 0.465 → 0.466 | [V] |
| 1. sıra korunur, 2–25 nöral ağırlıkla: 0.50 / **0.75** / 1.00 | 0.468 / **0.472** / 0.470 | youyouwou taraması [V] |
| 1. sıraya nöral ağırlık: 0.50 / 1.00 | 0.448 / 0.359 | busyaprime §7 [V] |
| Fragment kontrolü yalnızca liderde, sıkı kapılarla (V2 sırası üzerinde) | 0.472 → **0.477** | busyaprime m1 [V] |

### 1.2 Başarısız olanlar (bize çok şey söylüyor)

| Değişiklik | Sonuç | Ders |
|---|---|---|
| Daha uzun eğitilmiş nöral model (rastgele holdout'ta MRR 0.484'ten 0.718'e) | 0.472 → **0.453** | Rastgele holdout'un gösterdiği kazanç gizli teste geçmiyor |
| dmitriigluzdov'un kendi spec2mol'ü, aynı füzyonla | 0.465 → 0.459 | Nöral modelin kendisi kritik. Her model sanpier'inki gibi işe yaramıyor |
| NX izomer re-ranker | −0.058 / −0.008 | İzomer re-ranker'lar dördüncü kez kaybetti (bizde de iso005 −0.027) |
| Analog ebeveyn sayısı 6 → 20, engine-2 derinliği 7 | −0.008, −0.008 | Kapsamı ham olarak artırmak 1. sırayı bozuyor |
| Leader kuralını gevşetmek (vote 0.015, margin 0.08) | −0.004 | Lider hamlesi ancak sıkı kapıyla kazandırıyor |
| Provenance re-ranker, kütüphane kapısı 0.9, iki spektrumla açmak | ±0 | – |

### 1.3 Forumdan çıkan doğrulama dersleri

- Yanlış kazananların yaklaşık %98'i doğru cevapla aynı formülde. Mesele izomer ayrımı. Aynı formüllü küçük bir "izomer paneli",
  genel MRR'dan çok daha hassas bir ölçü (udamliyanage 743254 [V]).
- Popülerlik önseli `enveda-np-examples` üzerinde +0.50 getiriyor, LB'de yalnızca +0.075. Sebep: bu moleküllerin %67'sinde cevap,
  PubChem penceresinde popülerlikle zaten 1. sırada. Public spektrumu olmayan enveda-180 moleküllerinde bu oran ~%0.
  **Yalnızca S2 benzeri set (public spektrumu olmayan, PubChem'den ulaşılabilen) üzerinde kazandıran değişiklik kabul edilmeli**
  (748524 ve 748068 yorumları [V]).
- Lokal anlamlılık LB'yi tahmin etmiyor: aynı yarışmada bir kazanç 2 kat fazlasıyla geçti, biri 30 kat eksik geçti, biri işaret
  değiştirdi (pathik1511 752735 [V]). Bizim r7'de kullandığımız 0.15–0.3× geçiş katsayısı da bununla uyumlu.
- Bir sınıf payı tahmini var: class-1 ~%28, class-2 ~%20, class-3 ~%52. Ama bu ekip PubChem kullanmıyor; onların "class-3"
  dedikleri bizim PubChem-only grubumuzu da içeriyor (welshonionman 748524 [V]).
- Ortamı sabitlemek gerekiyor (Python 3.12 imajı). Sabitlenmemiş kopya 0.441 yerine 0.427 aldı (749908 [V]).

## 2. Kalan puanlar nerede?

Yukarıdakileri birleştirince [I]:

1. **PubChem kanalı en büyük kova.** Kaldırınca −0.055. Yani public bölümdeki yaklaşık 7 molekül yalnızca oradan geliyor. Bu
   adayların bugün aldığı kanıt yalnızca parmak izi ve dokümantasyon (popülerlik). Spektrum kanıtı (forward model) sadece kısa
   listede ve MSG ICEBERG ile var. Buradaki seçim kalitesi ve spektrum kanıtı doğrudan puan.
2. **1. sıra kararı.** Bütün son kazançlar ya 1. sırayı korumaktan ya da çok sıkı kapılarla değiştirmekten geldi. 1. sırayı
   gevşek biçimde oynatan her şey kaybetti.
3. **2–25. sıralar** nöral skorlayıcıyla büyük ölçüde doymuş görünüyor: 0.75'ten 1.00'a çıkınca düşüş var. Burada kalan, daha
   iyi bir ikinci görüş (farklı bir model) ile sınırlı.
4. **Class-3:** kimse LB'de kazanç gösteremedi; host "PubChem'de yok, de novo gerekir" diyor. Kapalı kalıyor.

## 3. Kaldıraçlar, sıralı

Taban: takımın şu anki 0.477 notebook'u, ortamı sabitlenmiş halde. Tüm kaldıraçlar ayrı modül ve ayrı switch olarak eklenir.

### K1. ICEBERG PubChem atlası (PubChem adaylarına gerçek spektrum kanıtı)

- **Ne:** iceberg-ms.mit.edu, 91.4 M PubChem yapısı için tahmini MS/MS veriyor. Formül başına MGF/MSP dosyası, WebDAV
  (`/dav/`), pozitif ve negatif mod [V, site]. Host bunu açıkça kabul etti (745134). Model NIST'23 ile eğitilmiş ICEBERG, yani
  bizim MSG checkpoint'lerinden muhtemelen daha güçlü [I].
- **Neden:** 2. bölümdeki 1. kovaya doğrudan dokunuyor. PubChem adayları ilk kez kendi spektrumlarıyla sıralanabilir. Bu aynı
  zamanda üst takımların (0.51) public olmayan kaldıracı olabilir [I].
- **Spike (3–4 gün, sıfır slot):**
  1. Birkaç formül dosyası indir. Spektrum başına boyutu, mevcut NCE'leri ve adduct'ları ölç.
  2. S2 benzeri set (enveda-180 holdout, public spektrumu yok) ve DEV/FINAL PubChem-only cevapları için: cevabın formülünün dosyasını
     al. Cevabın ve en iyi 50 PubChem adayının atlas spektrumuyla sorgu spektrumu arasındaki cosine/entropi benzerliğiyle sırala.
     Bunu mevcut kanal sırasıyla karşılaştır. Ölçüler: R@1, R@5, MRR, izomer paneli.
  3. Boyut projeksiyonu: tüm PubChem tier'ı mı, yoksa her formülde popülerlik ilk-N mi, ya da kanalın 200'lük kısa listesine
     girebilecek adaylar mı? Spektrum başına ilk 20 tepe tutulursa ~200 bayt; 10 M spektrum yaklaşık 2 GB [I].
- **Kill:** S2'de PubChem-only cevaplarda R@1 kazancı +0.03'ün altında ya da atlas kapsaması %70'in altında → kapat.
- **1. gün sonucu (10-29, `scratch/atlas/RESULTS.md`):** Atlas'a shell'den erişilemiyor; desktop app browser'ından `/api/query_smiles` kullanıldı (yapı başına ~1.5 sn, 20 CE). WebDAV login istiyor, formül retrieval servisi kullanılamaz durumda. S2 (enveda-180, public spektrumu yok) kapsaması 50/50; bilinen NP'lerin 43/51'i NIST yüzünden kapalı. Aynı formüllü izomer panellerinde (gerçek timsTOF sorgu, cosine): rastgele panel MRR 0.97, zor panel (en benzer 9 izomer) **MRR 0.94, 25/28 birinci** (rastgele 0.31); Tanimoto ≥ 0.5 alt kümesinde 6/8. **Kill kriteri geçildi.** Sıradaki ölçüm: b2_chain / pcsel DEV PubChem listelerinde atlas cosine'ın mevcut MSG ICEBERG/GLACIER skorlarına göre katkısı (Hemre). Toplu çekim için atlas hesabı (WebDAV) ya da browser üzerinden yavaş çekim kararı gerekiyor.
- **Geçerse (1 hafta):** offline çekme betiği → özel Kaggle dataset'i (çekme ve işleme kodu pakette, host bunu şart koşuyor).
  Kanala atlas benzerliğini özellik olarak ekle. Önce (a) yalnızca PubChem kısa listesini yeniden sırala; sonra (b) promosyon
  kapısına kanıt olarak kat. Her biri ayrı LB probe'u.
- Temiz zincire taşınır: evet.

### K2. PubChem kanalında `cd_pairmulti` seçicisi

- **Ne:** Bizim çoklu-spektrum ağımız. FINAL seçici testinde R@25 base'e göre +0.042 ± 0.009 (1.158 cevap), zincirde
  +0.007/+0.012 (`reviews/pcsel-2026-10-14.md` [V]). Hiç temiz biçimde LB'ye çıkmadı: v71a koşturulamadı, stack1-v71b önce A+B'yi
  çalıştırıyordu.
- **Nasıl:** 0.477 tabanının PubChem kanalında, mevcut A+B + 5 fold-safe ortalamasına üçüncü görüş olarak `cd_pairmulti` ekle.
  Ağırlık önceden sabitlenecek (taramayla seçilmeyecek). Önce S2 ve FINAL replay, sonra 1 probe.
- Beklenti LB +0.002 / +0.005 / +0.010 [I]. Temiz zincire taşınır: evet. Süre: 2–3 gün.

### K3. Lider kararına yeni kanıt (yalnızca 1. sıra, sıkı kapılı)

- **Ne:** Spectral Parallax'ın lider kuralı bizim `frag_rescore.py`'mizi kullanıyor [V, notebook kodu]. Kapıları: aynı formül,
  ≥3 dengeli spektrum, ortalama/medyan/alt çeyrek fragment marjı, nöral z ≥ 0.18, kaynak oyları, `lib_max` < 0.9, eğitim yapısını
  hareket ettirmemek. Bu kurala iki yeni oy eklenebilir:
  (a) K1'den atlas benzerlik marjı;
  (b) GLACIER/ICEBERG marjı.
  Yeni oy ancak mevcut kapılara ek olarak sayılır; kapılar gevşetilmez (1.2'deki ders).
- **Ölçü:** S2 + izomer paneli; liderin değiştiği molekül sayısı ve bunların isabet oranı. Bir değişikliğin kabulü için 1. sıra
  isabeti ≥ %60 olmalı ve en az 15 değişiklik gerekli [I eşik].
- K1'e bağlı. Süre: 2–3 gün. Temiz zincire taşınır: evet.

### K4. Test-test yayılımı (host 752297'de açıkça izin verdi)

- **Ne:** Gizli test aynı ekstrelerden geliyor, aynı iskelete sahip ve benzer spektrumlu moleküller muhtemel [I]. Yüksek güvenle
  tanınmış bir test molekülü (class-1 tipi, `lib_max` ≥ 0.9), spektral olarak benzer komşularının adaylarında, kendisine yapısal
  olarak yakın olanlara küçük bir bonus verir. Yalnızca 2–25. sıralarda; lider korunur.
- **Ölçü:** enveda-180 ve np-examples'tan benzer molekül grupları kurulur; spike 2 gün. Kazanç S2'de 2 SE'yi geçmezse kapat.
- Beklenti küçük (+0.000 / +0.003) [I]. Temiz zincire taşınır: evet.

### K5. İkinci nöral görüş (2–25)

- **Ne:** sanpier modeline ek olarak `cd_pairmulti` ya da `specenc` puanı, RRF'e küçük ağırlıkla (ör. 0.25). Lider etkilenmez.
- **Risk:** 1.2'de iki kez görüldü; başka model genelde kaybettiriyor. Bu yüzden yalnızca S2 + izomer panelinde hem tek başına
  hem de ensemble olarak sanpier'i geçerse LB'ye çıkar.
- Beklenti 0 / +0.002 / +0.006 [I]. Süre 2 gün.

### Kapalı (yeniden açılmayacak)

İzomer re-ranker'lar, class-3 üretimi, analog ebeveyn ya da kapsam genişletme, ağırlık/eşik taramaları (`w_mid`, `rel`,
vote/margin), popülerlik ağırlığı ayarı, uzun eğitilmiş ya da başka nöral modelleri rastgele holdout'a bakarak almak.

## 4. Ölçüm kuralları (tek sayfa)

1. **Lokal set:** S2 (enveda-180, public spektrumu olmayan holdout; cevap yalnızca PubChem'den ulaşılabilir) + bizim 606
   moleküllük `b2_chain` replay'i + aynı formüllü izomer paneli. np-examples yalnızca kontrol amaçlı, karar için değil.
2. **Kabul:** S2'de > 2 SE kazanç, hiçbir liste tipinde > 1 SE kayıp yok, kazanç yalnızca 1. sıradan gelmiyor. Model değişikliğinde
   ≥ 3 seed.
3. **LB:** her probe tek değişiklik, 0.477 tabanının üzerinde, ortam sabit. Değerlendirme:
   - Δ ≥ +0.004 → tut;
   - −0.004 < Δ < +0.004 → nötr; lokal güçlüyse bundle'a girer;
   - Δ ≤ −0.004 → at.
   
   |Δ| < 0.010 ise iki varyant arasında seçim yapılmaz.
4. **Tam boy koşu:** Kaggle'da gizli ölçeğe yakın süre ölçülür (taban zaten saatler alıyor). K1 ve K2 bütçeyi taşırmamalı;
   süre aşımında switch kendiliğinden tabana döner.
5. **Kayıt:** her probe `docs/experiments.md`'ye satır olarak girer; bugünkü 0.477 dahil, eksik satırlar 10-30'da tamamlanır.

## 5. Haftalık plan

| Hafta | İş | LB slotu |
|---|---|---|
| 10-30 → 11-05 | Takımın 0.477 notebook'unu repo'ya al (`submissions/`), ortamı sabitle, son aşamalarını local replay'e bağla (`neural_candidate_features`, `effective_query_spectra` dump'ları). S2 setini kur. **K1 atlas spike.** K2 için S2/FINAL replay | 1–2 (K2) |
| 11-06 → 11-12 | K1 geçtiyse atlas dataset'i + kanal (a). K4 spike | 2–3 (K1a, K2 tekrar ya da bundle) |
| 11-13 → 11-19 | K3 (atlas + forward oyları lider kuralına). K5 lokal | 2–3 |
| 11-20 → 11-26 | K1(b) promosyon kanıtı. Geçenlerden bundle 1 | 2–3 |
| 11-27 → 12-04 | Bundle 2, tam boy süre kontrolleri, temiz zincire taşınacak kaldıraçların listesi | 2 |
| 12-07 | Takım birleşmesi ve public notebook yayını kapanıyor | – |

Owner'lar r7'deki gibi. İlker: Kaggle koşuları ve atlas çekimi (Mac'te internet var). Hemre: S2 harness'ı, K2, K3. Coding
agent'lar: modüller ve testler.

## 6. Beklenti [I]

- Hiçbir şey tutmazsa 0.477'de kalırız.
- K2 ile K3 orta değerde tutarsa 0.480–0.485, yani bugünkü gold çizgisi civarı.
- K1 gerçek bir kaldıraçsa (PubChem-only kovasında 1. sıraya 2–4 molekül daha) 0.49–0.50 mümkün.

Gold çizgisi 6 haftada muhtemelen yükselecek; ilk 18'e girmek için K1'in çalışması gerekiyor.

## 7. İlk üç iş (yarın)

1. Atlas: WebDAV'dan 5 formül dosyası indir. Boyut, NCE, adduct ve format notu çıkar (İlker, Mac, 1 saat).
2. S2 setini kur: enveda-180 holdout, public spektrumu olmayanlar, cevap PubChem tier'ında ±10 ppm içinde (Hemre ya da agent).
3. Takımın bugünkü 0.477 notebook'unu repo'ya al ve logla; kimin ne gönderdiğini netleştir.

## Kaynaklar

Notebook'lar (`kaggle.com/code/…`): busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way (§5, §7),
romantamrazov/casmi-2026-spectral-parallax (lider kuralı kodu), dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures
(§5–6), youyouwou/casmi26-v116ms2ds (ağırlık taraması), heliosli/happy-to-make-the-dataset-public-if-it-helps,
sanpier/pubchem-neural025-lb-0-466, zhangyiji/casmi26-c-v22-neural-xpool.

Discussion (`…/discussion/<id>`): 743254, 748524, 748068, 752735, 752846, 749908, 751300, 753400, 745134, 752297.

Atlas: https://iceberg-ms.mit.edu/
