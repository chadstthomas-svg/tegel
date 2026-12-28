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
   straight to step 5, or to step 3 if it has a drafter. A `.basalt` file you made yourself is listed too, if its model family is one that setup knows. Below that, each
   model comes in one or more sizes, called quants, with the Hugging Face account that made the file. Each size shows its download, what it
   takes of this PC's VRAM and RAM for a chat of up to 128K tokens, and whether it fits. [Which one is recommended](#which-size-is-recommended).
   A model that Tegel cannot run on your cards is not in the list.
3. **What it is for,** only for a model with a drafter: coding, chat, writing stories or a mix. The answer sets whether the
   [drafter](#the-drafter) is recommended; the next question lets you change that.
4. **Download and conversion.** The files come from Hugging Face, at a fixed version, and are checked by their SHA-256. Tegel then makes its own
   `.basalt` file from them and compares the two. After that it offers to delete the downloads; without a yes they stay. Until the comparison
   has passed, the file is called `NAME.basalt.unchecked`. If you stop setup before that, the next start compares it when you choose the model.
5. **Settings.** Three choices, and a fourth to set the values yourself. *Recommended* gives a chat up to 128K tokens (131,072), *Longer
   context* up to 256K (262,144) where the model and the memory allow it. *Leave room for other programs* keeps the 128K, but leaves 1 GB of
   each card free where it can, and unloads the model after 10 minutes without a question. By hand you can change the context, the
   cards, the memory left free and the port. The settings are written to
   `basalt_config.json`. A file that is there already is never replaced without asking, and the old one is kept beside it.
6. **Start.** Setup shows the command to start Tegel later, and starts it now if you like. Before that it offers to [tune](#tune), where there
   is something to tune; Enter alone means later. The page only shows the command for it.

You can stop at any time. What is downloaded stays, and the next setup goes on from there. In the browser, closing the page stops nothing;
setup ends by itself after ten minutes without a page and without work.

## Which size is recommended

A 4-bit file (IQ4, Q4), the smallest of them, if it fits this PC with a chat of 128K tokens and leaves 2 GB of RAM free. If it does not, the
next smaller class that fits. A larger file is never recommended, but it stays in the list with its numbers. Fewer
of its experts fit in VRAM, so it writes slower.

Setup recommends a smaller file before a shorter context: the instructions and tools of a coding agent alone can fill much of 32K.
If no file of a model fits with 128K, setup says what is missing. A shorter context can then be set only [by hand](install.md#by-hand).

## What a size takes

The numbers are calculated from the sizes of the model's parts, for a chat of 128K tokens, or for the model's longest one if that is shorter:

- **VRAM:** the model without its experts, the conversation, and the program's buffers. VRAM beyond that holds experts, and RAM then needs
  less. If the conversation of Qwen4-35B-A3B or Qwen3.8-Flash-Next does not fit, [it lies in RAM](oldgpu/LONG_CONTEXT.md), and the numbers show it there.
- **RAM:** the experts that are not in VRAM, and 4 GB beside them: 2 GB for the program and 2 GB that it leaves free. It is compared with what
  is free now, so closing other programs can change the answer.
- **Slower: ... read from the SSD:** the experts do not all fit in RAM, and the missing ones are read when they are needed.
- **Slower: ... run from RAM:** a model without experts does not fit in VRAM, and a part of its layers is computed from RAM.
- **Does not fit:** even that is not enough, and the size cannot be chosen. About 0.6 GB of each card count as taken by the driver and a desktop.

Qwen4-35B-A3B also has an n-gram table that stays in the file: 11 GB in the two smaller sizes, 20 GB in the others. A token waits for its
rows unless RAM has kept them, so RAM beyond the shown number still helps.

[What each model needs](oldgpu/MEMORY.md) has more on this.

## The drafter

A drafter is a small extra model that proposes the next words. The model checks each of them, so its answers stay the same and only the speed
changes. What setup shows was measured with the same prompts with and without it. It is recommended for the uses that got faster, and off for
those that did not. For Qwen4-35B-A3B it is a file of its own, [DFlash 2 by RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(Apache 2.0): setup downloads 0.8 GB, makes a file of 0.4 GB from it and sets it as `mtp`. It takes about 0.2 GB of the card. Muse Glimmer
and Qwen3.8-27B have theirs in the model's file, and `spec` turns it on or off.

## Tune

```sh
bin/tegel tune                 # the model in basalt_config.json; with several, add its alias
bin/tegel tune --for coding    # the answer to its question: coding, chat, stories or mix
bin/tegel tune --full          # everything there is to try, without the time limit
bin/tegel tune --undo          # the settings from before it
```

The engine sets most things by itself at each start. Tune measures what it does not. It first lists what it will try, and what not and why:

| Setting | Choices | Tried where |
|---|---|---|
| Cards (`gpu`, `gpu-mode`) | one or both | the PC has two, and one alone holds as much of the model in memory |
| Drafter (`mtp`, `spec`) | on or off | the model has one and its file is there |
| CPU threads (`pool-workers`) | all cores, the performance cores, the cores of one die of 6 or more | the CPU computes a part of the model, and its cores are not alike |
| N-gram table (`ple-io`) | on the drive or in RAM | Qwen4-35B-A3B and Flash-Next on Linux, with RAM to spare for the whole table |
| First card (`gpu`) | either | two different cards are used |

It starts the model on a free port with each choice and times whole turns, in the order A B B A: a follow-up question in a chat of about
8,000 tokens for coding and a mix, a new chat of about 2,000 tokens for chat and stories, and up to 256 tokens written. The text is of the
kind you name. For a mix it is one turn each of code, chat and story. Before each start for the n-gram table, the table is dropped from the
system's page cache, as if the text were new to the PC.

A setting changes only if both of its runs were faster than both of the other's, by at least 3 % and by more than the runs of one choice
differ. Otherwise the present one stays. The time of the whole turn decides; the result shows reading and writing apart. The answers stay
the same, since neither the model nor its precision changes.

It takes about 5 minutes at most, and says what it did not get to. The cards must be free: stop Tegel, and close games. Ctrl+C stops it and
changes nothing. The old settings file stays beside the new one under another name; comments in it are not in the new one. The numbers, with
date, version and model, are in `basalt_config.tune.json`. They are for this PC only.

## Another model from Hugging Face

The last choice takes a link to a repository with GGUF files, a link to one of its files, or `owner/repository`. It works only for the model
families in [the README's tables](../README.md#models-on-old-cards), also for other versions and sizes of them.

- After you pick a size, setup reads only the beginning of the files, up to 20 MB each, and the converter judges by it whether Tegel can use
  them on your card. If not, it says why, and nothing large is downloaded.
- If it can, setup shows how large Tegel's own file gets, what the size takes and whether it fits, and asks before it downloads. Until then
  the need is estimated from the file sizes alone, so a size with a calculated need is recommended before the others.
- The context is 128K here too, or the longest one that the file names, if that is shorter.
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
