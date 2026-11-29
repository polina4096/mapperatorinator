# Mapperatorinator, fast inference fork

A fork of [OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) that generates a map for a 60s song in 1.2-2.5s on an RTX 2060 Super (20x-28x faster than upstream) and in 3.5-6s on an M3 Max (60x). Same model, same weights, same sampling rules.

What is different here:

- On Apple silicon the audio encoder and the decode loop run on a new [MLX](https://github.com/ml-explore/mlx) backend with custom Metal kernels. A map for a 60s song generates in 3.5-6s on an M3 Max (60x).
- On NVIDIA GPUs a new decoder made of LLM-generated CUDA kernels replaces the stock loop. A map for a 60s song generates in 1.2 to 2.5s on an RTX 2060 Super (20x-28x) and in 0.35-0.8s on an RTX 5090 (19x-23x). Cards without tensor cores are covered too: a GTX 1660 Ti takes 4-6s (8x).
- Both backends decode several tokens per step by guessing ahead and keeping only the guesses the model confirms. With the same random numbers they emit the same tokens as the stock PyTorch loop. The half precision default on RTX and GTX 16 cards is the one exception, see [Correctness](#correctness).
- Three small tools: `quick.py` keeps the models loaded between maps, `mapset.py` generates several difficulties in one run, `known.py` tells you if the model knows a mapper or a beatmap.

The new backends are on by default and the commands are the same as upstream's.

[How it got faster](#how-it-got-faster) explains the work and has the measurements.

### Use this tool responsibly.
### Always disclose the use of AI in your beatmaps.

## Installation

You need:

- Python 3.10
- [Git](https://git-scm.com/downloads)
- [ffmpeg](http://www.ffmpeg.org/) on your `PATH`
- An NVIDIA GPU with a current driver, or an Apple silicon Mac.

Other hardware is expected to behave like upstream and was not tested.

### 1. Clone the repository

```sh
git clone https://github.com/polina4096/mapperatorinator.git
cd mapperatorinator
```

### 2. Create a virtual environment

```sh
python -m venv .venv

# In cmd.exe
.venv\Scripts\activate.bat
# In PowerShell
.venv\Scripts\Activate.ps1
# In Linux or MacOS
source .venv/bin/activate
```

### 3. Install PyTorch 2.10

```sh
# NVIDIA GPU
pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128

# Apple silicon
pip install torch==2.10.0 torchaudio==2.10.0
```

For anything else pick the command from the [PyTorch site](https://pytorch.org/get-started/locally/) and keep `torch` and `torchaudio` at 2.10. Both packages are needed.

### 4. Install the remaining dependencies

```sh
# Generation only
pip install -r requirements-inference.txt

# Or everything, including the web UI and training
pip install -r requirements.txt
```

The first generation downloads the model from Hugging Face. A run needs two checkpoints of about 830 MB each: the base model for timing and the one for your gamemode. They land in the normal Hugging Face cache. Set the `HF_HOME` environment variable to keep them somewhere else.

### What differs from the upstream instructions

- You do not need to install the CUDA toolkit. The PyTorch wheels bring their own CUDA runtime, and the kernels of this fork are compiled at run time with the NVRTC library that ships inside the wheel. A current NVIDIA driver is enough. The `cu128` wheels are the ones that were tested.
- `requirements-inference.txt` is new. It leaves out the packages that only the web UI, training and logging use (Qt, Lightning, wandb, TensorBoard, datasets). A full generation was run with only these packages on both test machines.
- MLX is installed automatically on Apple silicon by either requirements file.
- If SciPy fails to import on a very recent macOS with an error that mentions `_propack`, run `pip install scipy==1.14.1`. `requirements-inference.txt` already pins that version.

## Generating maps

The upstream command works unchanged and picks the fast backend for your hardware:

```sh
python inference.py audio_path="'path/to/song.mp3'" output_path="'path/to/output'" gamemode=0 difficulty=6.5 year=2022 export_osz=true
```

Arguments use [Hydra override syntax](https://hydra.cc/docs/advanced/override_grammar/basic/). Paths need both kinds of quotes, as shown. `configs/inference/default.yaml` lists every parameter and the [original README](README.upstream.md#command-line-inference) describes the common ones.

At start-up it prints which backend it uses, for example `Using the MLX backend (fp32)` or `Using the tree decoder (fp16)`.

### quick.py: keep the models loaded

```sh
python quick.py song.mp3 --gamemode 0 --difficulty 6.5 --seed 1 -- year=2022 cfg_scale=1.5
python quick.py --stop
```

The first call starts a background process that loads the models and compiles the kernels. Later calls only pay for the generation itself. The process listens on localhost only and exits after 15 idle minutes. `--stop` ends it right away and frees the GPU memory it holds, about 3.6 GB on the test card. Everything after `--` is passed on as Hydra overrides. Maps go to an `output` folder next to the repository unless you pass `--out DIR`.

### mapset.py: several difficulties of one song

```sh
python mapset.py song.mp3 --diffs 3.5 5.5 8 --gamemode 1
```

Start-up, audio decoding, the timing pass and the audio encoder run once per song. Every difficulty after the first only costs its own decode. The difficulties share one timing and are packed into a single `.osz`.

### known.py: check a mapper or beatmap id

```sh
python known.py https://osu.ppy.sh/users/2
python known.py "https://osu.ppy.sh/beatmapsets/1#osu/75"
python known.py --tags
```

It reads the tokenizer of the downloaded V32 model, so it needs no GPU and answers instantly. For a known mapper it prints the `mapper_id=` override. For a known beatmap it prints the mapper and descriptors the model has on record for it, ready to paste into a command. `--tags` lists every descriptor the model knows. V32 has no per-beatmap style entries, so on that model `beatmap_id` has no effect and the mapper plus descriptors are the way to borrow a map's style.

### Backend switches

| Setting                           | Default | Meaning                                                                                                                                                                                    |
| --------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mlx`                             | `true`  | Apple silicon backend. `mlx=false` gives the stock PyTorch path.                                                                                                                           |
| `tree_decoder`                    | `true`  | CUDA backend. `tree_decoder=false` gives upstream's CUDA graph loop.                                                                                                                       |
| `tree_precision`                  | `auto`  | `fp16` on RTX cards and on the GTX 16 series, `fp32` on older cards. `tree_precision=fp32` is the exact mode. It is 2 to 3 times slower on RTX cards and up to 1.5 times slower on GTX 16. |
| `mlx_speculate`, `tree_speculate` | `true`  | Guess ahead. `false` decodes one token per step.                                                                                                                                           |

Requests that the new backends do not cover fall back to upstream's code on their own. The CUDA backend also falls back, with a message, if its kernels cannot be set up.

## Generation Tips

- You can edit `configs/inference/v32.yaml` and add your arguments there instead of typing them in the terminal every time.
- All available descriptors can be found [here](https://osu.ppy.sh/wiki/en/Beatmap/Beatmap_tags).
- Always provide a year argument between 2007 and 2024. If you leave it unknown, the model might generate with an inconsistent style.
- Always provide a difficulty argument. If you leave it unknown, the model might generate with an inconsistent difficulty.
- Increase the `cfg_scale` parameter to increase the effectiveness of the `mapper_id` and `descriptors` arguments.
- You can use the `negative_descriptors` argument to guide the model away from certain styles. This only works when `cfg_scale > 1`. Make sure the number of negative descriptors is equal to the number of descriptors.
- If your song style and desired beatmap style don't match well, the model might not follow your directions. For example, its hard to generate a high SR, high SV beatmap for a calm song.
- If you already have timing done for a song, then you can give this to the model to greatly increase inference speed and accuracy: Use the `beatmap_path` and `in_context=[TIMING]` arguments.
- To remap just a part of your beatmap, use the `beatmap_path`, `start_time`, `end_time`, and `add_to_beatmap=true` arguments.
- To generate a guest difficulty for a beatmap, use the `beatmap_path` and `in_context=[GD,TIMING,KIAI]` arguments. Only for V31 model.
- To generate hitsounds for a beatmap, use the `beatmap_path` and `in_context=[NO_HS,TIMING,KIAI]` arguments. Only for V31 model.
- To generate only timing for a song, use the `super_timing=true` and `output_type=[TIMING]` arguments.

## How it got faster

### Results

The benchmark is a song of exactly 60 seconds, the V32 model, default sampling settings, standard at 6.8★ and taiko at 5.5★. The test machines are an Apple M3 Max with 36 GB and a PC with an RTX 2060 Super 8 GB and a Ryzen 5 3600 on Windows 11.

Generation time is measured with the models already loaded. It covers everything from the audio file to the finished `.osz`: audio decoding, both encoder passes, the timing pass, the map pass and post-processing. Each number is the mean over the same seeds for both sides. The fork keeps the encoder output of the last song in memory, so its numbers are for the second and later maps of a song. A new song costs a little more, see [New songs](#new-songs).

|                          | Upstream | Fork  | Speedup |
| ------------------------ | -------- | ----- | ------- |
| M3 Max, standard         | 386 s    | 5.8 s | 67x     |
| M3 Max, taiko            | 189 s    | 3.5 s | 54x     |
| RTX 2060 Super, standard | 49 s     | 2.5 s | 20x     |
| RTX 2060 Super, taiko    | 33 s     | 1.2 s | 28x     |

On the Mac the upstream path is the stock PyTorch loop on MPS. Its time depends a lot on the seed: the two standard seeds took 227 s and 546 s for maps of almost the same size, which makes the speedup 41x for one and 89x for the other. On the PC the upstream path is its CUDA graph loop in fp32, because the 2060 Super has no native bf16.

| RTX 2060 Super | PyTorch loop | Upstream default | Fork (fp32)  | Fork (fp16) |
| -------------- | ------------ | ---------------- | ------------ | ----------- |
| Standard       | 89 s (0.6x)  | 49 s             | 7.4 s (6.6x) | 2.5 s (20x) |
| Taiko          | 61 s (0.5x)  | 33 s             | 3.2 s (10x)  | 1.2 s (28x) |

The sampled maps differ between the columns, because each path draws its random numbers differently. Averaged over the seeds the maps are of comparable size on both sides.

Five more cards were tested on machines rented from vast.ai. The machines of the first three have server CPUs from 2016, and on them the Python code that plans the guesses between decode steps took about as long as the GPU step itself. That is why the planner was rewritten in Rust. The numbers below are with the Rust planner. The RTX 3060 and the RTX 4080 Super were measured before the planner started to use echoes (see [Several tokens per step](#several-tokens-per-step)) and would be somewhat faster now. The GTX 1660 Ti has no tensor cores and gets a mode of its own, described under [NVIDIA: the tree decoder](#nvidia-the-tree-decoder).

|                                  | Upstream | Fork   | Speedup |
| -------------------------------- | -------- | ------ | ------- |
| RTX 3060 (laptop chip), standard | 25.1 s   | 3.8 s  | 6.6x    |
| RTX 3060 (laptop chip), taiko    | 15.0 s   | 1.4 s  | 11x     |
| RTX 3060 Ti, standard            | 21.9 s   | 2.1 s  | 11x     |
| RTX 3060 Ti, taiko               | 14.7 s   | 1.0 s  | 14x     |
| RTX 4080 Super, standard         | 18.1 s   | 1.8 s  | 10x     |
| RTX 4080 Super, taiko            | 12.0 s   | 0.88 s | 14x     |
| RTX 5090, standard               | 15.3 s   | 0.79 s | 19x     |
| RTX 5090, taiko                  | 8.1 s    | 0.35 s | 23x     |
| GTX 1660 Ti, standard            | 51.5 s   | 6.2 s  | 8.3x    |
| GTX 1660 Ti, taiko               | 29.7 s   | 3.6 s  | 8.2x    |

#### New songs

The first map of a new song also has to run the two audio encoders. Upstream does that for every map, so this is the like-for-like comparison.

| First map of a new song  | Upstream | Fork   | Speedup |
| ------------------------ | -------- | ------ | ------- |
| RTX 2060 Super, standard | 49 s     | 3.2 s  | 15x     |
| RTX 2060 Super, taiko    | 33 s     | 1.8 s  | 18x     |
| RTX 5090, standard       | 15.3 s   | 0.87 s | 18x     |
| RTX 5090, taiko          | 8.1 s    | 0.39 s | 21x     |
| GTX 1660 Ti, standard    | 51.5 s   | 9.4 s  | 5.5x    |
| GTX 1660 Ti, taiko       | 29.7 s   | 5.2 s  | 5.7x    |

On the M3 Max encoding a song takes about 2 s. The GTX 1660 Ti pays the most, because without tensor cores its encoder runs in fp32.

#### Loading

Loading is a few seconds on either side and is paid once per process. The fork is a little quicker at it, since training-only imports are lazy and the PyTorch weights stay on the CPU.

| Python imports and model loading | Upstream | Fork  |
| -------------------------------- | -------- | ----- |
| M3 Max                           | 7.8 s    | 3.0 s |
| RTX 2060 Super                   | 6.6 s    | 5.6 s |

The first map in a fresh process is also slower than the later ones, because the fork compiles its decode graphs when it first needs them. On the PC the first map takes about 2.5 s longer. On the Mac the first standard map took 16 s and the next two about 11 s each, before it settled at 6 s. Taiko on the Mac took 7 s for the first map and 3.5 s from the second.

So a one-off `python inference.py` run, from starting Python to the finished map, looks like this:

| One-off command          | Upstream | Fork |
| ------------------------ | -------- | ---- |
| M3 Max, standard         | 549 s    | 19 s |
| M3 Max, taiko            | 185 s    | 11 s |
| RTX 2060 Super, standard | 46 s     | 11 s |
| RTX 2060 Super, taiko    | 41 s     | 9 s  |

If you generate more than one map, use `quick.py`. It keeps the process alive, so every map after the first costs only the generation time from the first table. On the PC that is 1.2 to 2.5 s per map against 9 to 11 s for separate commands.

### Where the time was going

V32 is a 219M parameter encoder-decoder, a modified Whisper. A song is cut into overlapping 16 s windows. For each window the encoder reads the spectrogram once, then the decoder writes the map one token at a time. This happens twice per song: a timing pass with the base model, then the map pass with the gamemode model. A 2 min 32 s song used for profiling has 84 windows per pass, and a standard map for it is about 10,000 tokens.

So the job is roughly 11,000 decoder steps at batch size 1. A single step of a model this small is far too little arithmetic to keep a GPU busy. This is what one map token cost before the fork:

|                                               | Time per map token |
| --------------------------------------------- | ------------------ |
| M3 Max, PyTorch on MPS                        | about 59 ms        |
| 2060 Super, plain `generate` loop             | 18 ms              |
| 2060 Super, upstream's CUDA graph loop        | 7.8 ms             |
| 2060 Super, reading every decoder weight once | roughly 1 ms       |

The last row is an estimate of the floor: about 100M decoder weights in fp32, read at the 380 GB/s of memory bandwidth measured on that card. Everything above it is overhead. Python, framework dispatch for hundreds of tiny operations, and sampling on the CPU with a GPU sync for every token.

Two conclusions came out of this. Removing overhead is worth much more than speeding up the math. And since a step is bound by reading the weights, extra rows that pass through the same weights in the same step are close to free. The main trick builds on the second point.

### Several tokens per step

Beatmap token streams are very regular. A hit object is a short group of tokens of fixed kinds: time, snapping, position, hitsound and so on. Many values repeat from the object before, and time moves forward by a handful of recurring gaps. So the next few tokens can often be guessed.

Each decoder step therefore carries a small tree. The root is the last token that is known for sure. Its children are guesses for the next token, their children are guesses for the one after, up to 16 rows in total. All rows run through the network as one batch. An attention mask makes each row see only the committed sequence and its own ancestors in the tree.

Sampling then walks the tree from the root. The root row holds the real distribution for the next token, and a token is sampled from it as usual. If that token happens to be one of the guessed children, the child's row already holds the real distribution for the following position, and the walk continues there. It ends at the first sampled token that was not guessed. The next step starts from that token.

The output does not change. Every position has its own random number assigned in advance, every distribution that gets used is exactly what the model computes for that prefix, and a guess only counts when the model samples precisely that token. Guessing decides how many tokens a step yields and nothing else. A wrong guess wastes a row of GPU work that would have been idle anyway.

The guesser has two sources. The first is statistics. Two count tables fill up while the map is being generated. One predicts the kind of the next token from the last few kinds. The other predicts the value from the last few values of the same kind. Time tokens are stored as gaps, so the statistics carry over from one window to the next. A few more tables know what an osu! map looks like: the beats of the timing pass give the snapping and the likely next times, hitsounds are counted per beat position, and positions that were used recently are offered again.

The second source is the model itself. A step ends at a wrong guess, and the rows below that guess were computed with one wrong token in their prefix. They still saw the real audio, and each of them drew with the random number of its own position. Such a draw is called an echo here. It is very often the token the model emits at that position once the prefix is right, because most tokens do not depend on the one that was wrong. After a wrong position refinement the echo of the following hitsound was right 98% of the time, where the statistics managed 61%. For the next time token it was 84 to 93% against 45%. The next step uses the echoes as its first guesses. The planner counts per token kind how often each sort of echo turned out right and trusts it accordingly. So it learns by itself that the refinement drawn below a wrong position is never right.

Planning a 16 row tree takes about 15 µs in Rust. The Python version of the planner gives the same trees and takes about 150 µs.

|                                                      | Tokens per step |
| ---------------------------------------------------- | --------------- |
| Taiko, tree of guesses with echoes                   | 6.7             |
| Standard, tree of guesses with echoes                | 3.8             |
| Taiko, tree of guesses from statistics only          | 5.5             |
| Standard, tree of guesses from statistics only       | 2.7             |
| Taiko, a single chain of guesses (the first version) | 2.2             |

Standard gains less because of the two position tokens of an object. The model draws them from wide distributions (11 and 29 likely tokens on average), and the fine position depends on the exact position of the object before. Of 14 refinements drawn below a wrong refinement of the previous object, none was right. So a standard map needs about one step per position whatever the guesser does. The benchmark maps have about 650 positions (objects and slider anchors) and currently take about 1.9 steps for each.

Classifier-free guidance (`cfg_scale`, descriptors, negative descriptors) is a second stream of rows over the negative prompt inside the same step, so guided generation stays on the fast path. On the Mac guidance adds about 45% to the run time. Before this, a guided standard map on the stock MPS path ran for about 18 minutes and then died out of memory on the 36 GB machine. The same command now finishes in about two minutes.

### Apple silicon: the MLX backend

PyTorch on MPS has nothing like CUDA graphs, so the per-token overhead cannot be removed from inside PyTorch. The fork rebuilds the network in MLX and reads the weights from the PyTorch model that gets loaded anyway. Gamemode fine-tunes and merged LoRAs carry over because of that.

- The encoder runs over all windows of the song in batches before decoding starts.
- The prompt of a window is processed in one compiled forward pass. Prompts are padded to a few fixed lengths so that compiled graphs are reused.
- A decode step is one function compiled with `mx.compile`. The logits processors, the top-p filter and the random draw for all rows are part of it, so a step never returns to Python or the CPU halfway.
- The key/value cache is never copied. New rows attend to the cache and to each other through a softmax that is computed in two parts.
- A step is a long chain of small matrix products that each wait for the previous one. MLX's general matmul is bound by latency in that situation, so the linear layers and attention products run in four custom Metal kernels. A 16 row step went from 5.9 ms to 4.5 ms.
- One more Metal kernel replaces the rotary embedding in the encoder. An encoder pass got about 20% faster.
- MLX's buffer cache used to grow to 25 GB during a run and cause stalls of several seconds. It is capped now.

Half precision was tried on the Mac and dropped. It was not faster end to end and it shifted the sampling distribution of a step by up to 2%, so the MLX backend runs in fp32.

### NVIDIA: the tree decoder

Upstream already has a CUDA graph loop that replays one captured forward pass per token and samples on the host. The tree decoder pushes the same idea further.

- One whole step is a single CUDA graph. It commits the rows that the previous step confirmed, runs the twelve decoder layers, applies the logits processors and does the nucleus draw. A step costs one graph replay and one small read-back.
- The decoder is rewritten for this architecture as LLM-generated CUDA kernels. Only the shapes are compiled in. The weights are loaded from the checkpoint as usual and repacked once into the layout the kernels read, so gamemode fine-tunes and merged LoRAs run on the same kernels. The kernels are compiled at run time with NVRTC, the compiler library inside the PyTorch wheel, called through `ctypes`. There is no build step and no toolkit to install. Compiled kernels are cached in `~/.cache/mapperatorinator-kernels`.
- On RTX cards the matrix products run on the tensor cores in fp16 (`mma.sync` with fp32 accumulation). The 2060 Super measured 7.0 TFLOPS in fp32 and 26.8 TFLOPS in fp16, so this matters a lot.
- The exact fp32 mode and cards without tensor cores have a product kernel made of plain FMAs. With a handful of rows, what decides the speed is how often the small operand has to be fetched. So a block keeps a stretch of the inputs in shared memory and each thread holds a 4 by 4 tile of sums in registers. On a GTX 1660 Ti the products of one step take 2.2 ms this way, against 3.0 ms with cuBLAS. The first two designs of this kernel were slower than cuBLAS.
- The GTX 16 series has no tensor cores, and half precision arithmetic is slower than fp32 there (a prompt pass in fp16 took five times longer). Its default keeps in fp16 only what a decode step reads from memory, the projection weights and the cached keys and values, and does all arithmetic in fp32. The prompt pass and the audio encoder stay in fp32 entirely. A step takes about 2.4 ms on a GTX 1660 Ti, down from about 4.5 ms.
- Cards with well over a hundred SMs (RTX 4090 and 5090 class) are not bound by memory bandwidth as a whole. What limits them is how much one SM can request per unit of time and the latency of each request. There the same kernels are launched as more and smaller blocks. On an RTX 5090 a step went from 0.51 ms to 0.43 ms.
- Each product kernel finishes the work that used to need separate kernels: bias, residual add, GELU, rotary embedding and the write into the key/value cache. RMSNorm weights are folded into the projection that follows. The weights are stored in the order the kernel reads them.
- Attention is one kernel per head. It computes scores, softmax and the weighted sum of values in a single pass over the cache, the idea known as flash-decoding. The warps of a block each take a share of the cache slots and merge their running maximum and sum at the end.
- Sampling is one kernel that does score processing, softmax, the top-p cut and the draw. It takes 15 µs. The same work as separate operations took about 190 µs.
- The inputs and outputs of a step live in pinned host memory that the kernels read and write directly. With the Windows display driver the usual copy calls around a graph replay cost about 120 µs per step. This way it is about 38 µs.

The first working version of the tree decoder needed 2.2 to 2.6 ms per step. The tensor core version needs about 1.2 ms, and that time is the same for 1 row or 16. Every step therefore carries a full 16 row tree. With the planner of today a step yields 3.7 standard tokens on this card and takes 1.14 ms, so the decode is at about 0.3 ms per map token, down from 7.8 ms with upstream's loop.

Half precision is only used where it is harmless. Weights and the cached keys and values are fp16. The residual stream, attention scores, softmax, norms and logits stay in fp32. Queries and attention weights are fp32 numbers split into two fp16 halves, so the tensor core products keep fp32 precision. The sums of squares for RMSNorm are accumulated as fixed-point integers, which makes them independent of the order in which GPU threads finish. A seed therefore reproduces the same map bit for bit.

The prompt pass of each window and the audio encoder were rebuilt the same way. The encoder takes about 11 ms per window on the 2060 Super. For a standard map of the 2 min 32 s song, with about 3,700 steps, the time splits like this:

| Part                            | Time      |
| ------------------------------- | --------- |
| Decode steps                    | 4.6 s     |
| Prompt passes                   | 1.8 s     |
| Audio encoder, two passes       | 1.8 s     |
| Guess planning and other Python | about 1 s |

### Start-up and the Python side

Once decoding was fast, the fixed costs became visible.

- The fast backends hold their own copy of the weights. The PyTorch copy now stays on the CPU and only moves to the GPU if a request falls back to the stock loop. On CUDA this cut the memory held by `quick.py` from 6.1 GB to 3.6 GB.
- Imports that only training needs are loaded lazily, and the audio file is decoded in a background thread while the models load. This saves about 2.5 s of start-up on the Mac.
- Building the prompt tokens of a window was rewritten without per-element tensor writes. It is 22 times faster and produces the same tokens.
- The guess planner caches its candidate lists and invalidates them exactly when the underlying counts change. A plan went from 108 µs to 45 µs and is identical to what the uncached planner produces.
- The planner and the rest of the work between two GPU steps also exist in Rust (`osuT5/osuT5/inference/treeplan`). On a fast desktop CPU the Python version is cheap. On the old server CPUs of the rented machines it took 210 to 320 µs per step, a fifth to a third of the step itself. The Rust version needs about 45 µs there, including the call from Python. Its plans were compared with the Python planner's on 41,000 recorded positions and the generated maps are byte for byte the same with it on and off, in every mode. Prebuilt libraries for Windows, Linux and Apple silicon are in the repository, so nothing has to be installed. On the 2060 Super PC it brought the time between steps from about 180 µs to 35 µs. On other platforms it is built with `cargo` if Rust is installed, and without it the Python planner runs as before.
- `quick.py` builds the config of a request from a cached copy. Composing it with Hydra took 0.12 s per map on the Mac, 0.22 s on the PC and 0.32 s on the rented machines. The cached path takes about 10 ms and gives the same config.
- Decoded audio is kept on disk in `~/.cache/mapperatorinator-audio` for the 16 most recent songs. Decoding takes 0.2 to 0.4 s, and it used to be repeated for every seed and difficulty of a song. The cached samples are bit for bit what the decoder returned. Set `MAPPERATORINATOR_AUDIO_CACHE=0` to switch it off.
- A one-off `inference.py` run still spends 3 to 6 s on Python imports and model loading, plus the warm-up of the first map. `quick.py` exists to pay that once.
- `mapset.py` shares everything that does not depend on the difficulty. Two taiko difficulties of a 2 min 32 s song took 26.9 s on the Mac, against 58 s as two separate runs.

### Correctness

Speed is worth nothing if the model's output changes, so each stage of the work was checked against the stock loop. The test gives the stock PyTorch loop and the new backend the same random numbers and compares the tokens they emit.

- On the Mac, in fp32, the tokens are identical on every slice that was compared: taiko (3,346 tokens), standard (1,146), mania 4K (2,610) and standard with guidance (3,790).
- On CUDA with `tree_precision=fp32` the tokens are identical on taiko (2,260 tokens) and on guided standard (4,541 tokens). On unguided standard one token out of 2,049 differed, at a position where two candidates had the same probability to within rounding. The test was repeated after the fp32 products moved from cuBLAS to the fork's own kernels: taiko (2,176 tokens) and standard (4,402 tokens) are identical.
- The CUDA default on RTX cards is fp16, and that mode is not bit-identical to fp32. Over about 2,900 real token positions its sampling distributions differ from fp32 by 0.06% on average (total variation distance), with a worst case of 3.6% at one position. A seed still gives the same map every time, but not the map that fp32 gives for that seed. Use `tree_precision=fp32` if you want the exact mode.
- The default on the GTX 16 series stores the weights and caches of a decode step in fp16 and computes in fp32. Over about 5,700 token positions its distributions differ from fp32 by 0.03% to 0.1% on average, like the RTX mode. One of those positions was off by 61%. It reacts just as strongly when only the weights or only the caches are rounded, so that is a sensitive spot of the model and not of one code path. On an RTX 5090 the tensor-core mode showed nothing above 2.4% in 3,700 positions of the same audio.
- The planner that uses echoes was checked the same way on every machine: the Mac (2,175 tokens), the 2060 Super, a 3060 Ti, a 5090 and a GTX 1660 Ti, all identical to the stock loop in fp32. The stock loop has to run with TF32 off for this (`NVIDIA_TF32_OVERRIDE=0`). On the 30 series and newer PyTorch otherwise uses TF32 for part of its arithmetic, and then the reference itself is what drifts (seen on the 3060 Ti: one token differed until TF32 was switched off). On CUDA in fp32 the maps of the benchmark seeds are the same files as before the change. On the Mac one of them changed, the seed with the near-tie from the next point. In fp16 a seed now gives another map than older versions of the fork, for the same reason.
- A seed gives the same map in a long-lived process as in a fresh one. The Mac backend used to carry its guess statistics from one map to the next. Guesses do not change what the model computes, but the shape of a step nudges the last bits of its sums, and one benchmark seed has a position where that decided a draw. The statistics are now reset for every map, as on CUDA.
- Guidance with prompts of different lengths is fixed, so it does not match the stock loop there. When the positive and negative prompts differ in length (for example 4 descriptors and 1 negative descriptor), the stock loop pads the shorter one and that prompt then attends to the padding. The new backends drop the padding, which is what the attention mask asks for. With as many negative descriptors as descriptors the prompts have the same length and the outputs match the stock loop.

### What did not help

- Running the second encoder pass in parallel with the timing pass. The GPU is saturated either way, on both machines.
- A guesser that only knows the beat grid. It did slightly worse than plain statistics, because the model's time tokens carry their own jitter. The beat tables that are in the guesser now are mixed with the statistics instead of replacing them, and that gives 2 to 9% fewer steps.
- Guessing the token at the quantile of a position's random number in the guesser's own estimate, instead of its most likely token. Worse for every token kind. The guesser is unsure about what the audio decides, not about the dice.
- Offering the eight most likely tokens of a dead row as guesses, on top of its echo. 3% fewer steps for standard and more steps for taiko.
- Shifting an echoed position by the error of the previous object's position. The coarse cell is then right 60% of the time instead of 35%, but the fine position only 4 to 24%, and that is the one the next step waits for.
- Rounds of 32 rows with a chain of guesses that is forced deep to collect echoes. A sixth more tokens per step, and a step that costs 13 to 18% more.
- Wider trees of 24 to 32 rows on the Mac. More tokens per step, but each step cost more than it gained.
- An fp16 convolution stem in the CUDA encoder. It doubled the encoder's error for a tiny gain.
- Merging the final attention reduction into the attention kernel, larger blocks in the matrix kernels and finer prompt padding on CUDA. Slower or no change.
- Loading the two models in parallel threads. `from_pretrained` in transformers is not thread safe.
- Folding the attention sums into the attention kernels to save 24 kernel launches per step, tried on the 30 and 40 series. A launch costs about 1 µs there, but the fused version needs one block per head instead of four and came out between 0.5% faster and 13% slower.
- Tuning the block shapes of the kernels per card. On a 3060, a 3060 Ti and a 4080 Super every shape that was tried landed within about 1% of the default.
- On the RTX 5090, touching a warp's share of the attention cache up front so that its loads overlap. Slower. A warp there already keeps several loads in flight.
- On the RTX 5090, launching each kernel of a step before the one before it has finished (programmatic dependent launch). The step time did not move.
- On the GTX 1660 Ti, the tensor-core kernels. The card executes them, at 5.9 ms per step. Half precision through cuBLAS was worse still.

### Limits

- V32 is the only model that was tested. Models with another backbone, beam search, `parallel=true`, `use_server=true` and super timing run on upstream's code as before.
- The web UI goes through upstream's inference server and was not tested with this fork. Expect upstream speed there.
- CUDA was measured on six cards: a 2060 Super on Windows, and a GTX 1660 Ti, a 3060, a 3060 Ti, a 4080 Super and a 5090 on Linux. Catch was not run on CUDA.
- On the 30 and 40 series the decode step is bound by memory bandwidth, like on the 2060 Super. Sweeping the block shapes of the kernels changed the step time by about 1%, so these cards share one setting. Cards with 120 or more SMs get the setting found on the 5090. The 4090 is one of them and was not measured.
- Rounds of 32 rows instead of 16 are supported on these cards (`TREE_WIDE=1`). Taiko and mania confirm about a sixth more tokens per step that way, but the step costs a tenth more, and the measured net gain was about 2% for taiko and nothing for standard. It is off by default.
- The tensor core kernels need an RTX card. The GTX 16 series uses the mode described above. On it the audio encoder and the prompt passes are plain fp32 arithmetic at the card's limit, and they take about half of the time of a map. Older cards (GTX 10 series and before) default to fp32 and were not tested.
- On a Mac, many generations back to back heat the machine up, and GPU throughput can drop to about a third until it cools down. A single run is not affected.

## See also

- [Original README](README.upstream.md)
- [Mapper Classifier](./classifier/README.md)
- [RComplexion](./rcomplexion/README.md)

## Credits

Mapperatorinator is the work of [OliBomby](https://github.com/OliBomby). This fork only changes how inference is executed. Thanks for such an amazing project!

Special thanks from the original project to:

1. The authors of [osuT5](https://github.com/gyataro/osuT5) for their training code.
2. Hugging Face team for their [tools](https://huggingface.co/docs/transformers/index).
3. [Jason Won](https://github.com/jaswon) and [Richard Nagyfi](https://github.com/sedthh) for bouncing ideas.
4. [Marvin](https://github.com/minetoblend) for donating training credits.
5. The osu! community for the beatmaps.

## Related works

1. [osu! Beatmap Generator](https://github.com/Syps/osu_beatmap_generator) by Syps (Nick Sypteras)
2. [osumapper](https://github.com/kotritrona/osumapper) by kotritrona, jyvden, Yoyolick (Ryan Zmuda)
3. [osu-diffusion](https://github.com/OliBomby/osu-diffusion) by OliBomby (Olivier Schipper), NiceAesth (Andrei Baciu)
4. [osuT5](https://github.com/gyataro/osuT5) by gyataro (Xiwen Teoh)
5. [Beat Learning](https://github.com/sedthh/BeatLearning) by sedthh (Richard Nagyfi)
6. [osu!dreamer](https://github.com/jaswon/osu-dreamer) by jaswon (Jason Won)
