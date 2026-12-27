# Masal kadrosu

Bu masal dünyası için sıfırdan tasarlanmış beş özgün 3D karakter: **Nar**, **Çini**, **Süreyya**, **Defne** ve **Lodos**.

| Dosya | Ne işe yarar |
| --- | --- |
| `index.html`, `vitrin.js` | Karakterlerin gezildiği vitrin sayfası (Three.js) |
| `malzeme.js` | Ten, saç, sim ve elbise rengi malzemeleri |
| `modeller/*.glb` | Karakterler; `-hafif` olanlar kalabalık sahneler için |
| `uretim/*.py` | Modelleri üreten kod |

## Modeller

Her GLB dosyasında iskelet, yüz ifadeleri (`gulumse`, `kirp`) ve beş hareket vardır: `bekle`, `selam`, `reverans`, `don`, `yuru`.
Birim metredir, karakter +z yönüne bakar. Saç, etek ve atkı kemikleri kök düğümün `yay` bilgisinde listelenir; `vitrin.js` bunları gerçek zamanlı sallar.

## Yeniden üretmek

```bash
pip install numpy scipy scikit-image pillow fast-simplification
python uretim/kadro.py          # hepsi
python uretim/kadro.py nar      # yalnızca biri
```

## Sayfayı yerelde açmak

```bash
python -m http.server 8000
```

Sonra tarayıcıda `http://localhost:8000` adresini aç.
