# Search-ASR inference walkthrough

The [animation](assets/trajectory-demo.gif) replays the paper's Appendix B.4.1:
listen, identify an uncertain entity, query the Web, read evidence, and transcribe.
The hypothesis `Quin 3.8 Max` is corrected to `Qwen 3.8-Max` in two assistant
turns with one Web call and no RAG call.

The query, two displayed search results, and final transcript are from
`Search_ASR_ICLR_2027_arxiv_v2.pdf`, pages 18–19. Both reasoning turns reproduce
the complete English presentation published in Appendix B.4.1; they are not
unpublished raw model traces. The animation runs at 25 fps over a 12.4-second
cycle. The timeline advances at a constant 125 pixels/second (5 pixels/frame),
without pauses or speed changes between segments. Stage durations follow their
visual distances; text finishes just before the next node. The final frame
provides reading time after the timeline is complete.
Text keeps fixed line breaks during its reveal to avoid layout jumps.
Animation timing is illustrative, not measured latency. The GIF is silent;
the waveform is computed from the matching released benchmark audio.

Open `trajectory-demo.html` locally for step selection, play/pause, and original
audio playback. For an HTTP preview, run from the `FunResearch/Search-ASR/` directory:

```bash
python3 -m http.server 8080 --bind 127.0.0.1
```

Then open <http://127.0.0.1:8080/examples/search_asr/docs/trajectory-demo.html>.
Retrieve benchmark audio with Git LFS first. No model inference, API key, or
live search is required. The HTML is not a hosted demo until separately deployed.

## Regenerate

Install `Pillow>=10` in a separate authoring environment, then run:

```bash
python tools/render_trajectory_demo.py
```

Use `--font-dir /path/to/fonts` for Arial, DejaVu Sans or Liberation Sans.
The renderer produces the GIF, static preview, and five stage images from
[`trajectory-demo.json`](assets/trajectory-demo.json) and the benchmark audio.

The visual follows a vertical inference notebook: the audio envelope leads to
an uncertain name, a query, recorded evidence, and an inline spelling correction.
The GIF and audio-enabled HTML are two views of the same recorded trajectory.
