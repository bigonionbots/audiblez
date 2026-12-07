# -*- coding: utf-8 -*-
import argparse
import os
import sys

from vibetome.voices import voices, available_voices_str


def cli_main():
    voices_str = ', '.join(voices)
    epilog = ('examples:\n' +
              '  vibetome book.epub -v af_sky -c\n' +
              '  vibetome book.epub -c --annotate --engine qwen -r word\n\n' +
              'web UI: vibetome-web (or docker compose up -d)\n\n' +
              'available Kokoro voices:\n' +
              available_voices_str)
    default_voice = 'af_sky'
    parser = argparse.ArgumentParser(epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('epub_file_path', help='Path to the epub file')
    parser.add_argument('-v', '--voice', default=default_voice, help=f'Choose narrating voice: {voices_str}')
    parser.add_argument('-p', '--pick', default=False, help=f'Interactively select which chapters to read in the audiobook', action='store_true')
    parser.add_argument('-s', '--speed', default=1.0, help=f'Set speed from 0.5 to 2.0', type=float)
    parser.add_argument('-c', '--cuda', default=False, help=f'Use GPU via Cuda in Torch if available', action='store_true')
    parser.add_argument('-r', '--readalong', choices=['word', 'sentence', 'paragraph'], default=None,
                        help='Also create <book>_readalong.epub with synchronized audio (EPUB 3 Media Overlays), '
                             'highlighting by word (English voices only; others fall back to sentence), sentence or paragraph')
    parser.add_argument('--chapters', default=None, metavar='LIST',
                        help='Chapters to read, by the # column of the chapter table, e.g. "3,5-7"')
    emo = parser.add_argument_group('emotion annotation (local LLM via Ollama)')
    emo.add_argument('--annotate', action='store_true',
                     help='Label each paragraph with an LLM and vary voice blend, speed and pauses per span')
    emo.add_argument('--annotate-only', action='store_true',
                     help='Only run the annotation pass and write <book>.annotations.json (no audio)')
    emo.add_argument('--ollama-url', default=None, help='Ollama server (default: $OLLAMA_URL or http://localhost:11434)')
    emo.add_argument('--ollama-model', default=None, help='Ollama model (default: $OLLAMA_MODEL or qwen2.5:7b-instruct)')
    emo.add_argument('--cast-model', default=None,
                     help='Ollama model for casting with --engine qwen (default: $OLLAMA_CAST_MODEL or the --ollama-model)')
    emo.add_argument('--emotion-map', default=None, metavar='FILE', help='YAML/JSON emotion map (see README)')
    emo.add_argument('--annotations', default=None, metavar='FILE',
                     help='Annotation sidecar path (default: <output>/<book>.annotations.json)')
    parser.add_argument('--readalong-bitrate', choices=['32k', '48k', '64k'], default='48k',
                        help='AAC bitrate of the audio inside the read-along EPUB (default 48k; 32k halves the size of 64k)')
    eng = parser.add_argument_group('voice engine')
    eng.add_argument('--engine', choices=['kokoro', 'qwen'], default='kokoro',
                     help='kokoro (fast) or qwen (Qwen3-TTS: a designed voice per character, about 1x real time; needs the qwen extra)')
    eng.add_argument('--cast', default=None, metavar='FILE',
                     help='Qwen cast JSON: voice descriptions and speaker mapping (default: <output>/<book>.cast.json, created on first run)')
    parser.add_argument('-o', '--output', default='.', help='Output folder for the audiobook and temporary files', metavar='FOLDER')

    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)
    args = parser.parse_args()

    if args.cuda:
        import torch.cuda
        if torch.cuda.is_available():
            print('CUDA GPU available')
            torch.set_default_device('cuda')
        else:
            print('CUDA GPU not available. Defaulting to CPU')

    from vibetome.core import main
    main(args.epub_file_path, args.voice, args.pick, args.speed, args.output, readalong=args.readalong,
         annotate=args.annotate, annotate_only=args.annotate_only, ollama_url=args.ollama_url,
         ollama_model=args.ollama_model, cast_model=args.cast_model or os.environ.get('OLLAMA_CAST_MODEL'),
         emotion_map=args.emotion_map, annotations_path=args.annotations,
         chapter_numbers=parse_chapter_list(args.chapters), engine=args.engine,
         cast_path=args.cast, readalong_bitrate=args.readalong_bitrate, device='cuda' if args.cuda and args.engine == 'qwen' else None)


def parse_chapter_list(spec):
    """'3,5-7' -> [3, 5, 6, 7]"""
    if not spec:
        return None
    out = []
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


if __name__ == '__main__':
    cli_main()
