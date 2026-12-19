# Alpenglow Studio

*Built with Claude over one evening of iterations: starting from hex values sampled out of a phone photo of a pink Norwegian sky, through a skyline search rewritten twice and a print grain rebuilt until it stopped looking like a grid, to the decision to print the sky as well, because a smooth gradient next to screen-printed rock gave the trick away.*

Upload a mountain photo and get it back as a screen print: the app detects the sky, replaces it with a sunset gradient, and prints sky and mountains in a few ink colors on the same paper.

![Alpenglow Studio: demo image with the preset "Norwegen · Rosa Polarhimmel"](assets/hero_norwegen.jpg)

## Before and after

The original photo with a plain blue sky, and the same photo after one pass through the app:

![Before and after](assets/vorher_nachher.jpg)

## Presets

Every preset brings its own sky gradient, light source, mountain ink and print colors.

| | |
|---|---|
| ![Dolomiten · Enrosadira](assets/preset_dolomiten.jpg) **Dolomiten · Enrosadira** | ![Polarnacht](assets/preset_polarnacht.jpg) **Polarnacht** |
| ![Aurora · Polarlicht](assets/preset_aurora.jpg) **Aurora · Polarlicht** | ![Mono · Ultramarin](assets/preset_mono_ultramarin.jpg) **Mono · Ultramarin** |
| ![Riso · Fluo Pink & Teal](assets/preset_riso_mehrfarbdruck.jpg) **Riso · Fluo Pink & Teal** (*Mehrfarbdruck*) | ![Fade into the paper](assets/preset_auslauf_ins_papier.jpg) **Norwegen**, fading into the paper at the top |

## What it does

- **Sky detection:** finds the ridge line automatically; a PNG with a transparent sky is used as the mask directly.
- **Two print techniques:** *Irisdruck* prints the sky as one blended gradient ink; *Mehrfarbdruck* overlays two inks at their own screen angles.
- **15 sky presets**, all colors adjustable.
- **Series mode:** upload several photos at once; all are printed with the same settings and grain, downloadable as a ZIP.
- **Vector export (SVG):** every ink as vector paths, scalable to any size, plus one black separation per ink for real screen printing.
- **Settings as a text file:** download your settings and load them again later.
- **DESIGN.md for web UI:** generates a matching design system (colors, contrast, components, CSS tokens) from the current preset.

## The interface

The interface is in German. Here is what the sidebar sections mean:

| In the app | Meaning |
|---|---|
| **Drucktechnik** | Print technique. *Irisdruck* prints the sky as one smooth blended gradient; *Mehrfarbdruck* overlays two ink colors for a more graphic look. |
| **Himmel-Preset** | Ready-made sky moods, such as polar night, golden hour or northern lights. |
| **Himmelsverlauf** | Fine-tune the sky gradient: colors, light source, horizon. |
| **Himmel im Druck** | How the sky prints: texture, grain, glow on the snow, fade into the paper at the top. |
| **Berge im Druck** | How the mountains print: paper and ink color, contrast, detail, grain, misregistration (*Passerversatz*). |
| **Freistellung** | Adjust the cutout between mountains and sky. |
| **Ausgabe** | Design size, vector export and random seed. 1800 px gives the best grain; use the vector export for larger output. |
| **Design-System** | Download a DESIGN.md for web interfaces in the style of the current preset. |

Without an upload, the app opens with the demo image `demobild.jpg`.

## Install and run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Credits

Demo photo (`demobild.jpg`) by [Prashant Bhati](https://unsplash.com/@prashant_2075) on [Unsplash](https://unsplash.com/photos/sNJmj60mNx8).
