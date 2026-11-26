"""Predict photophysical properties with a selected five-member PaiNN ensemble."""
import argparse
import contextlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predictor_webapp import app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xyz', type=Path, help='XYZ coordinates in angstroms')
    parser.add_argument('--charge', type=int, required=True, choices=(-1, 0, 1))
    parser.add_argument('--model', choices=('dft', 'xtb'), default='dft',
                        help='training geometry of the ensemble (default: dft)')
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Output exists; choose a new filename.')
    try:
        xyz = args.xyz.read_text(encoding='utf-8')
        symbols, _, _, _ = app.parse_xyz_text(xyz)
        if sum(symbol in app.C.TRANSITION_METALS for symbol in symbols) != 1:
            parser.error('Use a mononuclear transition-metal complex.')
        app.torch.set_num_threads(1)
        with contextlib.redirect_stdout(sys.stderr):
            app.PREDICTORS[args.model] = app.Predictor(args.device, args.model)
            result = app.run_prediction({'xyz': xyz, 'filename': args.xyz.name,
                                         'charge': args.charge, 'model': args.model})
        encoded = json.dumps(result, indent=2, allow_nan=False) + '\n'
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(encoded)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Prediction failed: {exc}\n')
    print(args.output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
