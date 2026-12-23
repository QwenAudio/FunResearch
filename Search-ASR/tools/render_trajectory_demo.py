"""Render the recorded Search-ASR paper trajectory using Pillow, without inference.

Run: python tools/render_trajectory_demo.py [--font-dir /path/to/fonts]
Produces a README GIF, a static preview, and five interactive-demo stage images.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import wave

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'examples/search_asr/docs/assets'
W, H = 1440, 1360
BG = '#faf8f2'
BORDER = '#d9ddd5'
TEXT = '#233b35'
MUTED = '#66736c'
FAINT = '#a9b0a7'
TEAL = '#207a65'
RUST = '#b16a3c'
STAGES = ['Listen', 'Spot uncertainty', 'Search the Web', 'Read evidence', 'Transcribe']
TEXT_FINISH_LEAD_S = 0.08
EVIDENCE_SECOND_RESULT_S = 0.32
EVIDENCE_REASONING_START_S = 0.56


def timeline_position(stage, progress, data):
    """One distance/time mapping across every segment, including boundaries."""
    elapsed = sum(data['stage_seconds'][:stage]) + progress*data['stage_seconds'][stage]
    return min(data['timeline_y'][-1],
               data['timeline_y'][0] + elapsed*data['timeline_px_per_second'])


def fonts(folder=None):
    roots = ([Path(folder)] if folder else []) + [
        Path('/System/Library/Fonts/Supplemental'),
        Path('/usr/share/fonts/truetype/dejavu'),
        Path('/usr/share/fonts/truetype/liberation2'),
    ]
    for root in roots:
        for regular, bold in [('Arial.ttf', 'Arial Bold.ttf'),
                              ('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf'),
                              ('LiberationSans-Regular.ttf', 'LiberationSans-Bold.ttf')]:
            if (root / regular).is_file() and (root / bold).is_file():
                return {k: ImageFont.truetype(str(root / (bold if weight else regular)), size)
                        for k, size, weight in [('title', 44, True), ('heading', 28, True),
                                               ('body', 25, False), ('small', 20, False),
                                               ('label', 19, True), ('entity', 40, True)]}
    raise RuntimeError('Arial, DejaVu Sans or Liberation Sans required; use --font-dir.')


def envelope(path, count=90):
    with wave.open(str(path)) as audio:
        if audio.getsampwidth() != 2 or audio.getnchannels() != 1:
            raise ValueError('Expected 16-bit mono benchmark audio')
        duration = audio.getnframes() / audio.getframerate()
        data = audio.readframes(audio.getnframes())
    samples = struct.unpack('<' + 'h' * (len(data) // 2), data)
    peaks = []
    for i in range(count):
        window = samples[i * len(samples) // count:(i + 1) * len(samples) // count]
        peaks.append(math.sqrt(sum(x*x for x in window) / max(1, len(window))))
    scale = max(peaks) or 1
    return [max(.05, x / scale) for x in peaks], duration


def render(stage, progress, data, env, duration, f):
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)

    def text(x, y, value, font='body', color=TEXT):
        d.text((x, y), value, font=f[font], fill=color)

    def wrap(x, y, value, width, font='body', color=TEXT, spacing=34, visible=None):
        # Wrap the complete text first so partially revealed words never reflow.
        consumed = 0
        line = ''
        for word in value.split():
            candidate = (line + ' ' + word).strip()
            if line and d.textlength(candidate, font=f[font]) > width:
                shown = line if visible is None else line[:max(0, visible-consumed)]
                text(x, y, shown, font, color)
                consumed += len(line)+1
                y += spacing
                line = word
            else:
                line = candidate
        if line:
            shown = line if visible is None else line[:max(0, visible-consumed)]
            text(x, y, shown, font, color)
            y += spacing
        return y

    def reveal(value):
        # The text writes itself along the trajectory; no dashboard scene changes.
        elapsed = progress * data['stage_seconds'][stage]
        end = data['stage_seconds'][stage]-TEXT_FINISH_LEAD_S if stage in (1, 2) else None
        fraction = min(1, elapsed/end) if end else min(1, progress*3.5)
        return value[:max(1, math.ceil(len(value)*fraction))]

    text(54, 30, 'SEARCH-ASR  /  INFERENCE NOTES', 'label', TEAL)
    text(54, 69, 'From sound to spelling.', 'title')
    text(1060, 35, 'ONE RECORDED EXAMPLE', 'label', MUTED)
    text(1060, 72, 'Audio → search → transcript', 'small', MUTED)
    d.line((54, 137, 1386, 137), fill=BORDER, width=2)

    ys = data['timeline_y']
    labels = [('Audio', 'Listen first'),
              ('Hypothesis', 'Uncertain spelling'),
              ('Web query', 'Resolve the name'),
              ('Evidence', 'Read and reason'),
              ('Transcript', 'Preserve the rest')]
    d.line((87, ys[0], 87, ys[-1]), fill=BORDER, width=2)
    # Constant screen-space velocity: stage durations are proportional to distance.
    evidence_elapsed = progress * data['stage_seconds'][3]
    endpoint = timeline_position(stage, progress, data)
    d.line((87, ys[0], 87, endpoint), fill=TEAL, width=3)

    for i, (y, (label, sub)) in enumerate(zip(ys, labels)):
        done = i <= stage
        d.ellipse((77, y-10, 97, y+10), fill=TEAL if done else BG,
                  outline=TEAL if done else BORDER, width=2)
        text(120, y-25, label, 'heading', TEXT if done else FAINT)
        text(120, y+16, sub, 'small', MUTED if done else FAINT)
        if i == stage:
            text(54, y-40, f'0{i+1}', 'label', TEAL)
        if i > stage:
            text(360, y-11, '· · ·', 'heading', FAINT)

    # Audio is the starting point; its real envelope remains visible in every frame.
    for i, v in enumerate(env):
        x = 361+i*6.35
        h = 5+v*68
        reached = stage > 0 or i/len(env) <= progress
        d.line((x, 210-h/2, x, 210+h/2), fill=TEAL if reached else BORDER, width=3)
    text(1010, 185, f'{duration:.2f} seconds', 'heading')
    text(1010, 224, 'Original benchmark audio', 'small', MUTED)
    d.line((350, 281, 1386, 281), fill=BORDER, width=1)

    if stage >= 1:
        name = reveal(data['initial_entity']) if stage == 1 else data['initial_entity']
        text(360, 309, name, 'entity', RUST)
        if stage != 1 or progress*data['stage_seconds'][1] >= 0.40:
            width = d.textlength(data['initial_entity'], font=f['entity'])
            d.line((360, 357, 360+width, 357), fill=RUST, width=2)
            text(780, 319, 'An AI tool in a research task', 'body', MUTED)
        text(360, 392, 'TURN 1 · <think> · PAPER TEXT', 'label', TEAL)
        visible = len(reveal(data['reasoning_turn1'])) if stage == 1 else None
        wrap(360, 428, data['reasoning_turn1'], 1000, 'body', TEXT, 32, visible=visible)

    if stage >= 2:
        text(360, 550, 'web_search', 'label', TEAL)
        query = reveal(data['query']) if stage == 2 else data['query']
        text(360, 583, query, 'heading')
        text(1080, 554, '1 call · turn 1', 'small', MUTED)
        d.line((350, 647, 1386, 647), fill=BORDER, width=1)

    if stage >= 3:
        text(360, 685, '01', 'label', TEAL)
        text(408, 682, data['evidence'][0]['title'], 'body')
        text(408, 722, '“…work, research, and long-horizon tasks.”', 'small', MUTED)
        if stage == 4 or evidence_elapsed >= EVIDENCE_SECOND_RESULT_S:
            text(360, 774, '02', 'label', TEAL)
            text(408, 771, data['evidence'][1]['title'], 'body')
            text(408, 811, '“…their newest flagship AI model…”', 'small', MUTED)
        text(360, 853, 'Two of five recorded results shown', 'small', MUTED)
        if stage == 4 or evidence_elapsed >= EVIDENCE_REASONING_START_S:
            text(360, 907, 'TURN 2 · <think> · PAPER TEXT', 'label', TEAL)
            fraction = (min(1, max(0, (evidence_elapsed-EVIDENCE_REASONING_START_S)
                                   / (data['stage_seconds'][3]-EVIDENCE_REASONING_START_S
                                      -TEXT_FINISH_LEAD_S))) if stage == 3 else 1)
            visible = max(1, math.ceil(len(data['reasoning_turn2'])*fraction))
            wrap(360, 943, data['reasoning_turn2'], 1000, 'body', TEXT, 32, visible=visible)

    if stage == 4:
        d.rectangle((344, 1090, 1386, 1296), fill='#e8f1e9')
        d.rectangle((344, 1090, 348, 1296), fill=TEAL)
        x, y = 368, 1105
        text(x, y, data['initial_entity'], 'body', RUST)
        old_width = d.textlength(data['initial_entity'], font=f['body'])
        d.line((x, y+15, x+old_width, y+15), fill=RUST, width=2)
        text(x+old_width+26, y, '→', 'body', MUTED)
        text(x+old_width+78, y-4, data['final_entity'], 'heading', TEAL)
        wrap(368, 1155, data['transcript'], 984, 'body', TEXT, 31,
             visible=len(reveal(data['transcript'])))
    else:
        d.line((350, 1090, 1386, 1090), fill=BORDER, width=1)

    text(54, 1322, 'Paper trace · Appendix B.4.1', 'small', MUTED)
    text(770, 1322, 'Illustrative timing  /  1 Web call  /  2 assistant turns', 'small', MUTED)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font-dir')
    args = parser.parse_args()
    data = json.loads((ASSETS/'trajectory-demo.json').read_text())
    for i in range(4):
        distance = data['timeline_y'][i+1]-data['timeline_y'][i]
        expected = distance/data['timeline_px_per_second']
        if not math.isclose(data['stage_seconds'][i], expected, abs_tol=1e-9):
            raise ValueError('Stage duration must equal timeline distance / speed')
    audio = (ASSETS/data['audio']).resolve()
    if not audio.is_file():
        raise FileNotFoundError('Retrieve the benchmark audio with Git LFS first: '+str(audio))
    env, duration = envelope(audio)
    f = fonts(args.font_dir)
    for stage in range(5):
        render(stage, 1, data, env, duration, f).save(ASSETS/f'trajectory-stage-{stage+1}.png')
    preview = render(4, 1, data, env, duration, f)
    preview.save(ASSETS/'trajectory-preview.png')
    palette = preview.quantize(colors=128)
    frames = []
    frame_ms = data['frame_ms']
    if frame_ms < 20 or frame_ms % 10:
        raise ValueError('GIF frame_ms must be a multiple of 10 and at least 20')
    for stage, seconds in enumerate(data['stage_seconds']):
        n = round(seconds*1000/frame_ms)
        for frame in range(n):
            im = render(stage, (frame+1)/n, data, env, duration, f)
            frames.append(im.quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(ASSETS/'trajectory-demo.gif', save_all=True, append_images=frames[1:],
                   duration=frame_ms, loop=0, optimize=True, disposal=1)
    print(f'{len(frames)} frames; {sum(data["stage_seconds"]):.1f}s; waveform from {duration:.2f}s real audio')


if __name__ == '__main__':
    main()
