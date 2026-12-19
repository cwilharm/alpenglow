# Alpenglow Studio

Upload a mountain photo and get it back as a screen print: the app detects the sky, replaces it with a sunset gradient, and prints sky and mountains in a few ink colors on the same paper.

The interface is in German. Here is what the sidebar sections mean:

| In the app | Meaning |
|---|---|
| **Drucktechnik** | Print technique. *Irisdruck* prints the sky as one smooth blended gradient; *Mehrfarbdruck* overlays two ink colors for a more graphic look. |
| **Himmel-Preset** | Ready-made sky moods, such as polar night, golden hour or northern lights. |
| **Himmelsverlauf** | Fine-tune the sky gradient: colors, light source, horizon. |
| **Himmel im Druck** | How the sky prints: texture, grain, glow on the snow, fade into the paper at the top. |
| **Berge im Druck** | How the mountains print: paper and ink color, contrast, detail, grain. |
| **Freistellung** | Adjust the cutout between mountains and sky. |
| **Ausgabe** | Output size and random seed. |

The result can be downloaded as a PNG, and the settings as a text file.

Install and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```
