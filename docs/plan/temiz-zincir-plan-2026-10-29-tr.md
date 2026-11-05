<!-- index: Turkish clean-chain plan update of 2026-10-29: leaderboard and public-notebook scan (0.517 top, public line 0.465 -> 0.477 on the v4g assets), host rulings 10-17 .. 10-28 (NC allowed, author-published training code suffices, ICEBERG atlas, MIST, test-to-test), C0/C1a/C1b status, re-audit of the whitelist, new lever order, calendar to 12-14, decisions for Ilker -->
# Temiz zincir planı: güncelleme, 2026-10-29

> **Askıya alındı (10-29 akşam):** İlker temiz yolu bıraktı; güncel plan `devam-plani-2026-10-29-tr.md`. Bu belge kayıt için duruyor.

Bu belge `scratch/plan-2026-10-15/r7-fable-decision.md` (r7) planını günceller. r7'de değişmeyen kararlar geçerli kalır.
Burada yalnızca 16 Ekim'den bu yana değişenler ve bunlardan çıkan yeni sıra var.

İşaretler: **[V]** bugün Kaggle'dan okundu ya da repo'da görüldü. **[C]** başka bir belgeden aktarıldı. **[I]** çıkarım. Kaggle
okumaları 2026-10-29 öğleden sonra yapıldı: giriş yapılmadan, Kaggle'ın kendi web API'si ve sayfa metniyle. Hiçbir şey
gönderilmedi, push edilmedi, oylanmadı, yazılmadı.

## 0. Özet

1. **LB çok yukarı çıktı.** Zirvede 0.517 ve 0.513 var. Gold çizgisi 0.481 (18. sıra), silver 0.477 (216. sıraya kadar beraberlik),
   bronze 0.472 [V]. 4.336 takımın 527'si 0.47x bandında. Bizim takım (Arsokan) **0.477** ile 192. sırada (beraberlik). Son
   submission bugün 08:50 UTC'de yapılmış [V]. 0.477 public zincirin skoru olduğu için bu büyük ihtimalle temiz olmayan bir
   submission [I].
2. **Public zincir hâlâ temiz değil.** 0.460 üstündeki 133 public notebook'un 122'si `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`
   dataset'ini bağlıyor [C, busyaprime 10-29]. Bu dataset `fpnet_full1`, v3/v4b FPNet'leri, v4b ranker'ını, `fe_A/B/D`'yi ve
   `fp-models-v2`'yi değiştirmeden kopyalıyor [V, dataset kartı]. `casmi26-v4b-models` kartı bir aydır değişmedi: yalnızca kod MIT,
   ağırlıkların eğitim kodu yok [V]. Yani 0.477 de 0.451 gibi seçilemez. r7'nin temel varsayımı geçerli.
3. **Kurallar bizim lehimize gevşedi** (§1.3). Üç gelişme önemli:
   (a) 10-27: orijinal yazarın eğitim kodunu yayınlamış olması yeterli. Yeniden koşturmak ya da bit-bit aynı ağırlık üretmek gerekmiyor.
   (b) 10-17: NC lisanslar serbest.
   (c) ICEBERG PubChem atlası (91 M tahmini spektrum), MIST checkpoint'leri ve test spektrumları arası benzerlik kullanımı açıkça serbest.
   Bu yüzden **whitelist'in yeniden denetimi en ucuz ve en yüksek getirili iş** (§3, K1). Bazı ağırlıklar hiç eğitim yapmadan
   geri gelebilir.
4. **Bizim temiz zincir planın gerisinde.** C0 0.347, C1a 0.332, C1b'nin skoru repo'da yok [V]. 20 Ekim'den beri repo'da commit
   yok. r7'nin T1–T5 track'lerinin durumu repo'dan okunamıyor. 31 Ekim'deki kill tarihi (T4 engine-2, T5 forward) iki gün sonra.
5. **Yeni kaldıraç sırası** (§3, K2):
   - whitelist denetimi;
   - forward modeller (MIT runner + N1A kapsamı);
   - kendi spektrum↔yapı ağımızla "leader-safe" sıralama (2–25. sıralar);
   - `cd_pairmulti` PubChem seçicisi;
   - kendimiz kurduğumuz NP/LOTUS önselleri;
   - ICEBERG atlası (önce spike).
   
   Class-3 üretimi kapalı kalıyor.
6. **En büyük karar senin:** final seçimleri. Temiz 0.42 bugünkü LB'de yaklaşık 1.900. sıra; public 0.477 silver bandında.
   Host'un son cevapları seçenekleri değiştiriyor (§5, karar 1).

## 1. Dışarıda ne değişti (16 → 29 Ekim)

### 1.1 Leaderboard [V]

| | 16 Ekim | 29 Ekim |
|---|---|---|
| Takım sayısı | 3.399 | 4.336 |
| Zirve | 0.495 | **0.517** (parfyon), 0.513 (savchenko), 0.499, 0.496, 0.495 |
| Gold çizgisi | – | 0.481 (18 takım) |
| Silver / bronze alt sınırı | – | 0.477 / 0.472 |
| En iyi public notebook | 0.451 | 0.478 (heliosli; özel dataset de bağlıyor), on bir tanesi 0.477'de |
| Biz | 0.451, 29. sıra | 0.477, 192. sıra (beraberlik), 116 submission |

Skor dağılımı: 0.47x'te 527, 0.46x'te 570, 0.45x'te 297, 0.44x'te 273 takım var. Temiz bir 0.40 bugün 2.129. sıraya, 0.42 ise
1.929. sıraya denk geliyor. İlk on takımın hiçbir üyesi public notebook yazarı değil [C, busyaprime].

Gürültü: public bölümde yaklaşık 125–132 molekül var. Bir molekülü kaçırmaktan 1. sıraya taşımak 0.0076 ediyor, 2. sıradan 1. sıraya
taşımak 0.0038 [C, dariushafshar]. Aynı kod ve aynı girdilerle yapılan tekrar koşular 33 grubun 3'ünde 0.002–0.006 farklı çıkmış
[C, dariushafshar]. Buradan çıkan kural değişmiyor: |Δ| < 0.010 ile varyantlar arasında seçim yapılmaz.

### 1.2 Public zincir: 0.451'den 0.477'ye

| Adım | Notebook | Değişiklik | Public |
|---|---|---|---|
| 1 | dmitriigluzdov, *The Data Behind Spectra to Structures* | Ortak pipeline'ı tek dataset'ten koşturuyor. Ek olarak fold-safe FPNet, PubChem popülerlik, NP/LOTUS/NPAtlas üyelik önseli (+1.0) ve 0.5·ln(1+LOTUS ref), PubChemLite, CC BY ChEBI | 0.465 |
| 2 | sanpier, *PubChem + Neural025* | Nöral spektrum↔yapı skorlayıcı (`casmi-spectrum-model-v1`), son 25'e RRF ağırlığı 0.25 ile karıştırılıyor | 0.466 |
| 3 | romanrozen / kozykappa, *leader-safe V2* | 1. sıra 2. adımdaki gibi kalıyor, 2–25. sıralar nöral ağırlık 0.50 ile | 0.468 |
| 4a | alexchilton | 2–25. sıralar nöral ağırlık 0.75 ile | 0.472 |
| 4b | romantamrazov, *Spectral Parallax* | Eğitimsiz fragment kontrolü 1. sırayı değiştirebiliyor | 0.472 |
| 5 | busyaprime | 4b'nin lider hamleleri V2 sırasından, 2–25 4a'dan | 0.477 |

[V: notebook markdown'ları; tablo busyaprime'ın kendi tablosundan özetlendi.] Bundan önceki tekrarlanabilir büyük adımlar (+0.008
civarı) forward modellere daha çok molekülde kanıt vermekten geldi: N1A, yani [M+H]+ spektrumu olmayan moleküller için GLACIER
vekilleri, ve "N1 challenger". `rel 150` bir kez +0.006 getirdi. Yirmi kadar başka ayar düz kaldı [C, aryanawasthi 752356 ve
dariushafshar].

**Bize taşınabilenler** (temiz hale getirilebilir mi?):

| Kaldıraç | Public'te ne getirdi | Temiz yol |
|---|---|---|
| Nöral spektrum↔yapı skorlayıcı, leader-safe (2–25) | 0.465 → 0.472 (tek seferlik +0.007; birkaç bileşen) | Kendi `cd_pairmulti` / `specenc` ağımız var (`clean/train_specenc.py`). Ayrıca sanpier modeli Apache-2.0 (`prepare.py`, `config.json`, "training scripts"; eğitim betiğinin tam olup olmadığı kontrol edilecek) ve dmitriigluzdov `spec2mol` (eğitim kodu 10-28'de eklendi, CC BY-NC-SA, artık serbest) |
| Eğitimsiz fragment kontrolü, yalnızca lider | 0.472 → 0.477 birleşimde | Doğası gereği temiz. Bizde `frag_rescore.py` zaten var |
| N1A / forward kapsamı | iki soy üzerinde +0.008, +0.008 | MIT forward runner (r7 D3/T5) + onaylı MSG checkpoint'leri |
| NP/LOTUS/NPAtlas önselleri | ayrı ölçülmemiş | LOTUS/NPAtlas'tan kendi kodumuzla yeniden kurulmalı. dmitriigluzdov'un tablosunun üretim kodu yok (gugacloud 753900 istiyor) |
| PubChemLite adayları | işaret iki yönde (−0.003 / +0.004) | CC0, host "fine" dedi (751373). Parmak izlerini kendimiz hesaplarız |

### 1.3 Host kararları (16 → 28 Ekim) [V, thread metinleri]

| Tarih | Thread | Karar | Bize etkisi |
|---|---|---|---|
| 10-17 | 750330 (sabit) | Non-commercial (CC BY-NC vb.) açık kaynak veri artık serbest. NIST yasak | Lisans kaynaklı işler kapanır (CC BY ChEBI takası gibi). `prvsiyan` CC BY-NC-SA setleri lisans açısından sorun değil, ama yeniden üretilebilirlik şartı duruyor |
| 10-19 | 750612 | train.parquet ile eğitilmiş rakip ağırlıkları da orijinal eğitim kodu ister | Değişiklik yok |
| 10-21 | 748882 | Önceki temiz olmayan submission'lar ileriki temiz olanları diskalifiye etmez. **Ama "bilerek" uygunsuz ağırlıkla yapılan seçilmemiş submission'lar uygunluğu etkileyebilir.** Yazar eğitim kodunu yarışma sonuna kadar yayınlarsa o ağırlıklar uygun olur | Bugünkü 0.477 submission'ı bu cümleye takılır (§5, karar 2). Yazarlardan kod istemek gerçek bir yol |
| 10-22 / 10-26 | 751373 | Ara dosyalar (aday tablosu, ranker satırları) için üretim kodu gerekli, bit-bit değil, sürüm ya da indirme tarihi yeter. MS2DeepScore / FIORA-OS (public kütüphanelerle eğitilmiş) serbest; SIRIUS yasak; kimyasal dil/graf modelleri serbest; PubChemLite serbest. **MIST checkpoint'leri (Zenodo 23303289, MIT, MSG) serbest** | Yeni temiz bileşenler: MIST, MS2DeepScore, FIORA-OS |
| 10-26 | 752297, 751373 | **Test spektrumları arası etiketsiz, otomatik benzerlik kullanımı serbest** (ör. emin olunan bir test molekülü benzerinin sıralamasını etkileyebilir) | Ucuz, temiz bir kaldıraç |
| 10-26 | 749397 | Önceden eğitilmiş ağırlık çözümde nerede kullanılırsa kullanılsın (aday üretimi dahil) eğitim kodu ve veri gerekir | Değişiklik yok |
| 10-27 | 748882 | **"Orijinal yazar eğitim/üretim kodunu yayınladıysa (ör. public notebook), takım yeniden koşturmasa ve ağırlıklar bit-bit tutmasa da yeterli mi?" → Evet.** Yeniden üretilemeyen submission'lar sıralamadan bağımsız olarak LB'den kaldırılabilir; madalya da etkilenir. Değiştirilmiş aday tabloları için adımları belgeleyen kod gerekir | Whitelist'i bu kurala göre yeniden denetle (K1). Seçim kararı (§5) |
| 10-14 / 10-28 | 745134 | **ICEBERG PubChem atlası** (NIST'23 ile eğitilmiş ICEBERG'in 91 M PubChem yapısı için tahmini spektrumları) yazarların sunduğu model çıktısı olarak kullanılabilir. Çekme ve işleme kodu eklenerek özel dataset'te tutulabilir. Üyelik listesi de kullanılabilir | Potansiyel olarak büyük, temiz bir kaldıraç (K2-6) |
| açık | 753502, 753662, 753775, 753900 | Bir seçim temiz, öbürü değilse ne olur? Üretim kodu olmayan dataset'ler? Yazarlardan kod talebi | Cevaplar seçim kararını etkiler; takip edilecek |

## 2. Bizim durum (repo, 2026-10-29) [V]

- Branch `clean/c0-anchor`, son commit `b4670a4` (10-20). Sonrasında repo'da iz yok.
- **C0** (fold-safe `fpnet_fold0` bank + kendi gate'siz ranker'ımız; engine-2, ICE, GL yok; `fragnet`/`derivation` aileleri yok):
  **0.347**. r7 beklentisi 0.38–0.42 idi. v59a'ya (0.434) göre −0.087.
- Teşhis (392 fold0_np molekülü): class-2 benzeri listelerde C0 0.647, public engine 0.805; class-1 benzeri listelerde 0.766'ya
  0.804. Fark büyük ölçüde `fpnet_full1`'in bu yapıları görmüş olmasından geliyor (f.z 0.56'ya 0.22).
- **C1a** (library hit'lerde all-data ağ + "seen" ranker): **0.332**. Seen ranker, class-2 listelerde lib_max yüksekken library
  analoglarını öne alıyor.
- **C1b** (tek `fpnet_fold0` zinciri, C0 satırları + seen class-1 satırları ile fit edilmiş tek ranker; CV'de c2 listeleri 0.873/0.929,
  c1 listeleri 0.967/0.882): notebook ve preset hazır, **skoru loglanmamış**.
- C0/C1 preset'lerinde `PC_NET` hâlâ `fold0`. r7 D4'teki `cd_pairmulti` seçicisi (FINAL R@25 +0.042 ± 0.009) temiz zincire girmemiş.
- `docs/experiments.md` 64. satırda (pub-p1, "pending") kalmış. E2R2, stack1, iso005, C0, C1a, C1b ve bugünkü 0.477 eksik.
- Repo'dan okunamayanlar: T1 (`res_fragnet` yeniden kurulumu), T3 (satırlar + ranker), T4 (engine-2 yeniden eğitimi), T5 (forward
  runner parity), B1. Bunların durumunu Hemre ve sen bilirsiniz.

## 3. Kararlar (r7'nin üzerine)

### K1. Whitelist'i 10-26/10-27 kurallarına göre yeniden denetle, hemen (1 gün, sıfır GPU)

Her aday girdi için üç soru sorulacak: eğitim/üretim kodu public mi (yazar ya da başka biri), eğitim verisi izinli mi, çıktı
değiştirilmişse adımları belgeleyen kod bizde mi. Bit-bit eşitlik artık şart değil.

| Girdi | r7 hükmü | Yeniden bakılacak çünkü |
|---|---|---|
| `prvsiyan/casmi26-fp-models-v2` (engine 2 ağları) | Red: bit-exact eğitim kodu yok | Apache-2.0 eğiticisi (notebook'unun 18. hücresi) public. 10-27'ye göre yeniden koşturmak gerekmez. Açık nokta: parmak izi önbelleklerinin üretim kodu ve girdi veri sürümleri (gugacloud 753900 istedi). Kod çıkarsa **engine 2 eğitim yapmadan geri gelir** |
| `megayak/casmi26-simulated-ranker-rows` | Yalnızca geçici çözüm | Üretim kodu yok (753900). Hayır kalır, kod çıkarsa evet |
| `sanpier/casmi-spectrum-model-v1` | Yoktu | Apache-2.0, `prepare.py` + `config.json` + "training scripts". Eğitim betiğinin tam olup olmadığı ve verinin yalnızca train.parquet olup olmadığı dosyalardan doğrulanacak |
| `dmitriigluzdov` `spec2mol` (attributed assets içinde) | Yoktu | `TRAINING.md` (prep.py, train.py, komut) 10-28'de eklendi. CC BY-NC-SA artık serbest. Yalnızca o klasör alınır, dataset'in geri kalanı alınmaz |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | Temiz (C0 bank'ı) | Değişiklik yok |
| `dmitriigluzdov` NP bilgi tablosu, NP panel | Yoktu | 751 dış spektrumun harmonizasyon kodu yok (753900). Kendi LOTUS/NPAtlas türetimimizi yaparız |
| ahmedberatozer `fpnet_full1`, v3/v4b ağırlıkları, `fe_*`, ranker | Red | Kart değişmedi, eğitim kodu yok. Hayır kalır. **r7 D12 mesajı bugün hâlâ geçerli ve şimdi daha değerli:** kod yayınlarsa v59a/e006 soyu tümüyle uygun hale gelir (10-21 cevabı 3) |

Çıktı: `docs/competition/whitelist-2026-10-30.md`, her girdi için kanıt linkiyle. Yazarlara mesaj: ahmedberatozer (r7 D12 metni,
artık 10-27 cevabını da anarak) ve prvsiyan (önbellek üretim kodu). Ayrıca gugacloud'un 753900 başlığına destek.

### K2. Kaldıraç sırası (temiz zincir, C1b üzerine)

Beklenen kazançlar LB için. Lokal sonuçların LB'ye geçişi 0.15–0.3× (r7 D8 kalibrasyonu).

| # | Kaldıraç | Beklenen LB (düşük / orta / yüksek) | Dayanak | İş | Owner |
|---|---|---|---|---|---|
| 0 | C1b skorunu oku, logla | – | – | 0 | İ |
| 1 | Forward modeller: MIT `fwd_runner.py` + onaylı ICEBERG/GLACIER MSG checkpoint'leri, ardından N1A kapsamı | +0.010 / +0.020 / +0.035 [I] | Lokalde non-pool listelerde −0.04 ile −0.09 kayıp [C, r7 D3]; N1A public'te iki kez +0.008 [C]; C0'da forward tamamen kapalı | T5 parity (1e-4, 200 grup) 10-31'e kadar; ardından N1A | İ + A |
| 2 | Engine 2: K1 fp-models-v2'yi açarsa takılır, açmazsa r7 D2 yeniden eğitimi | +0.005 / +0.012 / +0.025 [I] | dA listeleri lokalde 0.14–0.155 kaybediyor [C, r7] | K1'e bağlı: 0–5 gün | H |
| 3 | Leader-safe nöral sıralama: kendi `cd_pairmulti` / `specenc` ağımız (ya da K1'den geçerse sanpier / spec2mol); 1. sıra korunur, 2–25'te ağırlık 0.5–0.75 | +0.003 / +0.008 / +0.015 [I] | Public 0.465 → 0.472 [V]. Bizim 2–25 sıralamamız daha zayıf, kazanç daha büyük olabilir | 2–3 gün; 606-molekül `b2_chain` replay | A |
| 4 | PubChem kanalı `cd_pairmulti` seçicisi (r7 D4, zincire hiç girmedi) | +0.002 / +0.005 / +0.010 | FINAL R@25 +0.042 ± 0.009, zincir +0.007/+0.012 [C] | 1–2 gün | A |
| 5 | Fragment kontrolü yalnızca 1. sırada, eğitimsiz (`frag_rescore.py` mantığı) | 0 / +0.003 / +0.006 | Public 0.472 → 0.477 birleşimde [V] | 1 gün | A |
| 6 | **ICEBERG atlas spike:** DEV/FINAL cevaplarının atlas üyeliği ve PubChem-only cevaplarda atlas spektrumuyla benzerlik sırası | ölçülmeden yok | 745134 izni [V] | 1–2 gün, ağ erişimi Mac'ten | İ |
| 7 | NP/LOTUS/NPAtlas önselleri, kendi türetimimiz | 0 / +0.003 / +0.008 [I] | 0.465 notebook'unun parçası, ayrı ölçülmemiş | 1–2 gün | T |
| 8 | Test-test benzerliği: emin class-1 kimliklerinden benzer test spektrumlarına analog yayılımı | 0 / +0.002 / +0.006 [I] | 752297 izni | 1–2 gün | A |
| 9 | MIST (MIT, MSG) bank ya da seçici olarak | ölçülmeden yok | 751373 izni | spike 1 gün | H |

Kapanan ya da kapalı kalanlar: C1a "seen chain" (0.332); class-3 üretimi (bizim gen3 nötr, blaiseyonga 753400'te negatif sonuç);
ayar taramaları (`w_mid`, `rel`, gate eşikleri); lisans kaynaklı takaslar (NC artık serbest). r7 D6'daki kapalı liste geçerli. Tek
değişiklik: atlas ve MIST, yeni izinli kaynak oldukları için spike olarak açıldı.

### K3. r7'den değişen tek kurallar

- D2'deki "fp-models-v2 as published: rejected" hükmü K1 sonucuna bağlandı.
- D11 (temiz olmayan submission yok) kural olarak duruyor. Ama bugünkü 0.477 submission'ı bunun uygulanmadığını gösteriyor (§5, karar 2).
- D10 seçim kuralı §5 kararına bağlandı.

## 4. Takvim, 10-29 → 12-14

Önemli tarihler: takım birleşmesi ve yeni giriş için son gün 12-07, public notebook yayınlama kapanışı 12-07, final 12-14 23:59 UTC [V].
Günlük 5 submission hakkı var.

| Tarih | İş | Kapı |
|---|---|---|
| 10-29 → 10-30 | C1b skorunu oku. Log onarımı (eksik 7 satır). K1 whitelist denetimi. Yazarlara mesajlar | Whitelist belgesi commit'te |
| 10-31 (Cuma) | **r7 kill tarihi:** T5 forward parity ve T4 engine-2. Yeşil olmayan C2'ye girmez | Parity 1e-4 ya da forward kapalı |
| 11-01 → 11-05 | **C2** = C1b + forward (+N1A) + engine 2 (K1'e göre hazır ya da yeniden eğitilmiş) + `cd_pairmulti` seçici. `b2_chain` replay, Kaggle'da tam boy validation (≤ 7.2 h), submit, UI'dan seç | Gate L / Gate B (r7 D8) |
| 11-03 → 11-12 | Kaldıraç 3 (leader-safe nöral) ve 5 (fragment lider), her biri ayrı tek değişiklik olarak C2 üzerine. 6 (atlas) ve 9 (MIST) spike'ları, sıfır slot | Spike: atlas üyeliği PubChem-only DEV cevaplarının ≥ %30'unu kapsamazsa kapat [I eşiği] |
| 11-13 → 11-24 | Geçen kaldıraçlardan bundle 1 ve 2. 7 ve 8 tek değişiklik olarak. Spike geçtiyse atlas kanalı | En fazla 4 slot/hafta |
| 11-25 → 11-27 | Son tek değişiklikler, **11-27 freeze** | – |
| 11-28 → 12-04 | Finalistler: tam boy koşular (≥ %20 süre payı), yeniden üretilebilirlik paketi (her ağırlık → eğitim kodu + komut + veri; her ara dosya → üretim kodu + sürüm/tarih) | Paketsiz aday uygun değildir |
| 12-07 | Kadro son | – |
| 12-09 | Seçimler (§5, karar 1'e göre) | – |
| 12-12 → 12-14 | Submission yok. 12-13'te seçim UI'dan tekrar kontrol | – |

Beklenen skorlar [I]:
- C2: 0.38–0.43.
- C2 + kalan kaldıraçlar: 0.40–0.45.
- K1 engine 2'yi ve bir nöral skorlayıcıyı eğitimsiz açarsa üst uç.
- ahmedberatozer kod yayınlarsa v59a/e006 soyu (0.443–0.451) ve üzerine leader-safe + fragment adımları uygun hale gelir; bu yol 0.47 civarına çıkabilir.

## 5. Senden beklenen kararlar

1. **Final seçimleri.** Bugünkü tablo:

   | Seçenek | Ne seçilir | Artısı | Riski |
   |---|---|---|---|
   | (i) İkisi de temiz (r7 D10) | En iyi iki temiz aday | Kural riski sıfır | Temiz 0.42–0.45 bugün 1.400–1.930. sıra civarı; madalya ancak üst sıralar toplu temizlenirse |
   | (ii) A temiz + B public soy | A temiz, B en iyi public-soy | B LB'de silver bandında | 753502 sorusu cevapsız (biri temiz biri değilse ne olur). 10-27: uygunsuz submission LB'den kaldırılabilir. 10-21: "bilerek" uygunsuz kullanım uygunluğu etkileyebilir |
   | (iii) İkisi de public soy | – | En yüksek public skor | 10-27'ye göre kaldırılma riski doğrudan |

   Öneri: varsayılan (i) olsun. Karar 12-04'te şu iki bilgiye göre gözden geçirilsin: host 753502'yi cevapladı mı, yazarlar kod
   yayınladı mı. Yazarlar kod yayınlarsa (ii)/(iii) da temiz hale gelir ve soru ortadan kalkar. Bu karar geri alınamaz ve
   tamamen senin.
2. **Bugünkü 0.477 submission'ı.** r7 D11'e aykırı. Kimin yaptığını netleştir. Ekip mesajı kuralı yeniden söylesin. 10-21 cevabındaki
   "knowingly … on unselected submissions" cümlesi artık somut bir risk. Gelecek submission'lar için onay kapısı (r7 D11) devam etsin.
3. **Yazarlara mesajlar** (K1): ahmedberatozer ve prvsiyan'a bugün gönderilsin mi, kimden? Öneri: evet. Maliyeti düşük, opsiyon değeri çok yüksek.
4. **T4/T5 sahipliği:** 10-31 kill tarihine iki gün var. Durum bilinmiyor. Hemre ile bugün netleştirilmeli.

## 6. Riskler (r7 §5'e ek)

| Risk | Olasılık / Etki | Önlem |
|---|---|---|
| Temiz zincir C2'de de 0.40 altında kalır | O / Y | Önce forward ve engine 2 (en büyük liste-tipi etkiler). K1 eğitimsiz yol açabilir. Kaldıraçlar ayrı ayrı kapıdan geçer |
| Takım içi temiz olmayan submission'lar devam eder | O–Y / Y | Karar 2. Onay kapısı. Seçimler 12-09 ve 12-13'te UI'dan kontrol |
| Atlas boyutu ve erişimi (91 M spektrum, WebDAV) | O / O | Önce üyelik listesi ve DEV cevaplarıyla spike. Yalnızca aday evreni indirilir. Çekme betiği pakete girer |
| Kaggle GPU kotası (30 saat/hafta/hesap) | O / O | C2 validation İlker hesabında, spike'lar sıfır GPU |
| Host kararlarının yorumu değişir | D–O / Y | Her girdi için kanıt linkli whitelist; açık thread'ler haftalık takip |

## 7. Kaynaklar

Thread'ler (`https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/<id>`):
750330 (NC serbest), 748882 (10-21 ve 10-27 cevapları), 748065, 750612, 751373 (ara dosyalar, MIST, MS2DeepScore/FIORA),
749397, 752297 (test-test), 745134 (ICEBERG atlas), 752541, 753502, 753662, 753775, 753900 (açık), 752356 (0.464 üzerinde
deneyler), 753400 (class-3 negatif sonuç), 753525 (gürültü), 750252 (DiffMS/HMDB).

Notebook'lar (`https://www.kaggle.com/code/<yol>`): `busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way`,
`dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures`, `sanpier/pubchem-neural025-lb-0-466`,
`romantamrazov/casmi-2026-spectral-parallax`, `heliosli/happy-to-make-the-dataset-public-if-it-helps`,
`dariushafshar/casmi26-the-public-chain-version-by-version`.

Dataset'ler (`https://www.kaggle.com/datasets/<yol>`): `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`,
`ahmedberatozer/casmi26-v4b-models`, `sanpier/casmi-spectrum-model-v1`, `sanpier/catalogue-experiment-saner`,
`dmitriigluzdov/casmi26-natural-product-knowledge-table`.
