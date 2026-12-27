# The setup

```sh
bin/tegel setup            # questions in the terminal
bin/tegel setup --web      # the same in the browser
```

It takes a PC from the unpacked archive to a running model. Both ways do the same steps. On Windows a double click on `bin\tegel.exe` opens the
browser, as long as there is no `basalt_config.json` in Tegel's folder; with one, it starts Tegel. Nobody has tried this on Windows yet.

## The steps

1. **This PC.** `tegel doctor` checks the driver, the card and Python. If one of them is missing, setup says how to get it and stops.
2. **Model and size.** What is in the models folder already comes first, under "On this PC". It needs no download, and choosing it leads
   straight to step 4. A `.basalt` file you made yourself is listed too, if its model family is one that setup knows. Below that, each
   model comes in one or more sizes, called quants, with the Hugging Face account that made the file. Each size shows its download, what it
   takes of this PC's VRAM and RAM, and whether it fits. The largest size that fits is recommended; if none does, the smallest that runs.
   A model that Tegel cannot run on your cards is not in the list.
3. **Download and conversion.** The files come from Hugging Face, at a fixed version, and are checked by their SHA-256. Tegel then makes its own
   `.basalt` file from them and compares the two. After that it offers to delete the downloads; without a yes they stay. Until the comparison
   has passed, the file is called `NAME.basalt.unchecked`. If you stop setup before that, the next start compares it when you choose the model.
4. **Settings.** Three choices, and a fourth to set the values yourself: context length, cards, memory left free, port. They are written to
   `basalt_config.json`. A file that is there already is never replaced without asking, and the old one is kept beside it.
5. **Start.** Setup shows the command to start Tegel later, and starts it now if you like.

You can stop at any time. What is downloaded stays, and the next setup goes on from there. In the browser, closing the page stops nothing;
setup ends by itself after ten minutes without a page and without work.

## What a size takes

The numbers are calculated from the sizes of the model's parts, for the recommended context:

- **VRAM:** the model without its experts, the conversation, and the program's buffers. VRAM beyond that holds experts, and RAM then needs
  less.
- **RAM:** the experts that are not in VRAM, and 4 GB beside them: 2 GB for the program and 2 GB that it leaves free. It is compared with what
  is free now, so closing other programs can change the answer.
- **Slower: ... read from the SSD:** the experts do not all fit in RAM, and the missing ones are read when they are needed.
- **Slower: ... run from RAM:** a model without experts does not fit in VRAM, and a part of its layers is computed from RAM.
- **Does not fit:** even that is not enough, and the size cannot be chosen. About 0.6 GB of each card count as taken by the driver and a desktop.

Qwen4-35B-A3B also has an n-gram table that stays in the file: 11 GB in the two smaller sizes, 20 GB in the others. A token waits for its
rows unless RAM has kept them. So the larger sizes are recommended only if RAM has room for the table too, though they fit without it.

[What each model needs](oldgpu/MEMORY.md) has more on this.

## Another model from Hugging Face

The last choice takes a link to a repository with GGUF files, a link to one of its files, or `owner/repository`. It works only for the model
families in [the README's tables](../README.md#models-on-old-cards), also for other versions and sizes of them.

- After you pick a size, setup reads only the beginning of the files, up to 20 MB each, and the converter judges by it whether Tegel can use
  them on your card. If not, it says why, and nothing large is downloaded.
- If it can, setup shows how large Tegel's own file gets, what the size takes and whether it fits, and asks before it downloads. Until then
  the need is estimated from the file sizes alone, so a size with a calculated need is recommended before the others.
- The context is the shortest one proposed for the family.
- A few checks need the values in the file, so in rare cases the conversion still refuses it after the download.
- Drafters and image parts in the repository are left out. BF16 and F32 files are listed only if there is nothing else, or by a link to
  the file.
- Repositories that are private or ask for a login do not work here: [by hand](install.md#by-hand).

## Where things are

| Option | Default | Holds |
|---|---|---|
| `--models-dir DIR` | `models` in Tegel's folder | the downloads and the `.basalt` files; take another disk with this |
| `--config FILE` | `basalt_config.json` in Tegel's folder | the settings, see [configuration](configuration/index.md) |

The page of `--web` can be opened only on this PC, and other websites cannot use it.

## Start it later

`bin/tegel open` starts Tegel with the settings in its folder and opens the browser; without settings it opens the setup. For an entry in the
menu of a Linux desktop, run this once in Tegel's folder, and again after moving it:

```sh
sed "s|@DIR@|$PWD|" data/tegel.desktop > ~/.local/share/applications/tegel.desktop
```
