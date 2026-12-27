# The setup

```sh
bin/tegel setup            # questions in the terminal
bin/tegel setup --web      # the same in the browser
```

It takes a PC from the unpacked archive to a running model. Both ways do the same steps. On Windows a double click on `bin\tegel.exe` opens the
browser, as long as there is no `basalt_config.json` in Tegel's folder; with one, it starts Tegel. Nobody has tried this on Windows yet.

## The steps

1. **This PC.** `tegel doctor` checks the driver, the card and Python. If one of them is missing, setup says how to get it and stops.
2. **Model and size.** Each model comes in one or more sizes, called quants: a smaller one takes less memory and is less accurate. The size
   recommended for this PC is marked. Beside each stand the download, the free disk it needs, a measured speed where there is one for your
   cards, and what speaks against it. A model that has not run on cards like yours cannot be chosen.
3. **Download and conversion.** The files come from Hugging Face, at a fixed version, and are checked by their SHA-256. Tegel then makes its own
   `.basalt` file from them and compares the two. After that it offers to delete the downloads; without a yes they stay.
4. **Settings.** Three choices, and a fourth to set the values yourself: context length, cards, memory left free, port. They are written to
   `basalt_config.json`. A file that is there already is never replaced without asking, and the old one is kept beside it.
5. **Start.** Setup shows the command to start Tegel later, and starts it now if you like.

You can stop at any time. What is downloaded stays, and the next setup goes on from there. In the browser, closing the page stops nothing;
setup ends by itself after ten minutes without a page and without work.

"Picks the same next word as the original model" is measured on the replies of about 400 conversations: how often the size and the
full model would write the same next token. Qwen4: UD-IQ4_XS 93.8 %, UD-Q6_K 95.6 %, Q8_0 95.8 %; NemoChonk UD-Q4_K_XL 97.2 %. Sizes
without the line have not been measured this way.

## Another model from Hugging Face

The last choice takes a link to a repository with GGUF files, a link to one of its files, or `owner/repository`. It works only for the model
families in [the README's tables](../README.md#models-on-old-cards), also for other versions and sizes of them.

- After you pick a size, setup reads only the beginning of the files, up to 20 MB each, and the converter judges by it whether Tegel can use
  them on your card. If not, it says why, and nothing large is downloaded.
- Such a model has not been tested with Tegel. The disk and memory shown are estimates from the file sizes, and the
  context is the shortest one proposed for the family.
- A few checks need the values in the file, so in rare cases the conversion still refuses it after the download.
- Drafters and image parts in the repository are left out.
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
