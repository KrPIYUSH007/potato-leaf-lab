import argparse
from .download import download
from .prepare import prepare, validate_manifest


def main():
    parser = argparse.ArgumentParser(description='Potato Leaf Lab data and model experiments')
    sub = parser.add_subparsers(dest='command', required=True)
    get = sub.add_parser('download', help='Download and verify Mendeley dataset version 1')
    get.add_argument('--data', default='data/raw')
    get.add_argument('--workers', type=int, default=8, choices=range(1, 17))
    prep = sub.add_parser('prepare', help='Audit and create immutable grouped image partitions')
    prep.add_argument('--data', default='data/raw')
    prep.add_argument('--out', default='reports/data-v1')
    prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--dhash-distance', type=int, default=4)
    prep.add_argument('--groups', help='Optional CSV: path,group for known same-plant/session images')
    check = sub.add_parser('validate', help='Verify partitions and optionally all image file hashes')
    check.add_argument('--manifest', default='reports/data-v1/manifest.csv')
    check.add_argument('--data', help='Dataset root; when supplied, recompute every file hash')
    environment = sub.add_parser('training-env', help='Verify PyTorch and CUDA execution')
    environment.add_argument('--out', default='reports/training_environment.json')
    baseline = sub.add_parser('baseline', help='Train and validate frozen InceptionV3 + SVM')
    baseline.add_argument('--data', default='data/raw')
    baseline.add_argument('--manifest', default='reports/data-v1/manifest.csv')
    baseline.add_argument('--out', default='runs/baseline-v1')
    baseline.add_argument('--report', default='reports/baseline-v1')
    baseline.add_argument('--cache', default='runs/feature-cache')
    baseline.add_argument('--batch-size', type=int, default=16)
    baseline.add_argument('--workers', type=int, default=2)
    baseline.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    predict = sub.add_parser('predict', help='Classify an image with a saved baseline bundle')
    predict.add_argument('--model', default='runs/baseline-v1')
    predict.add_argument('--image', required=True)
    predict.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    def training_options(command):
        # Defaults reproduce the Phase IV v1 runs (C1/C2).
        command.add_argument('--variant', choices=['standard', 'weighted', 'sqrt-weighted'], required=True,
                             help='Loss: plain, class-weighted N/(K*n_c), or square-root class-weighted')
        command.add_argument('--out', required=True)
        command.add_argument('--report', required=True)
        command.add_argument('--epochs', type=int, default=50)
        command.add_argument('--patience', type=int, default=8)
        command.add_argument('--batch-size', type=int, default=32)
        command.add_argument('--learning-rate', type=float, default=1e-3)
        command.add_argument('--seed', type=int, default=42)
        command.add_argument('--optimizer', choices=['adam', 'adamw'], default='adam')
        command.add_argument('--weight-decay', type=float, default=0.0)
        command.add_argument('--schedule', choices=['constant', 'cosine'], default='constant')
        command.add_argument('--warmup-epochs', type=int, default=0)
        command.add_argument('--label-smoothing', type=float, default=0.0)
        command.add_argument('--augmentation', choices=['basic', 'strong'], default='basic')
        command.add_argument('--tta', action='store_true', help='Average original and flipped views at evaluation')
        command.add_argument('--width', type=float, default=1.0, help='Filter-count multiplier')
        command.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')

    cnn = sub.add_parser('cnn', help='Train the custom CNN from scratch and validate it')
    training_options(cnn)
    cnn.add_argument('--data', default='data/raw')
    cnn.add_argument('--manifest', default='reports/data-v1/manifest.csv')
    cnn.add_argument('--cache', default='runs/image-cache')
    cnn.add_argument('--init-from', help='Start from the feature layers of a cnn-pretrain bundle')
    cnn.add_argument('--limit', type=int, help='Smoke test: use only the first N images of each category per split')
    cnn_predict = sub.add_parser('cnn-predict', help='Classify an image with a saved CNN bundle')
    cnn_predict.add_argument('--model', nargs='+', required=True,
                             help='One bundle, or several for an equal-weight ensemble')
    cnn_predict.add_argument('--image', required=True)
    cnn_predict.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    cnn_eval = sub.add_parser('cnn-evaluate', help='Score one CNN bundle or an equal-weight ensemble')
    cnn_eval.add_argument('--models', nargs='+', required=True)
    cnn_eval.add_argument('--split', choices=['val', 'test'], default='val')
    cnn_eval.add_argument('--confirm-final-test', action='store_true',
                          help='Required for --split test; use once, for the locked final model')
    cnn_eval.add_argument('--report', required=True)
    cnn_eval.add_argument('--data', default='data/raw')
    cnn_eval.add_argument('--manifest', default='reports/data-v1/manifest.csv')
    cnn_eval.add_argument('--cache', default='runs/image-cache')
    cnn_eval.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    external = sub.add_parser('external-prepare', help='Audit external images against the project and cache them')
    external.add_argument('--archives', nargs='+', required=True, help='Image zip files, e.g. EB.zip LB.zip Healthy.zip')
    external.add_argument('--manifest', default='reports/data-v1/manifest.csv')
    external.add_argument('--out', required=True)
    external.add_argument('--cache', required=True)
    external.add_argument('--dhash-distance', type=int, default=4)
    external.add_argument('--workers', type=int, default=6)
    pretrain = sub.add_parser('cnn-pretrain', help='Pretrain the custom CNN on audited external images')
    training_options(pretrain)
    pretrain.add_argument('--external', required=True, help='Report directory from external-prepare')
    pretrain.add_argument('--holdout', type=float, default=0.05)
    pretrain.add_argument('--limit', type=int, help='Smoke test: N images per class for training and hold-out')
    args = parser.parse_args()
    if args.command in ('cnn', 'cnn-predict', 'cnn-evaluate'):
        from . import cnn as cnn_commands
        if args.command == 'cnn':
            cnn_commands.run_cnn(args)
        elif args.command == 'cnn-evaluate':
            cnn_commands.run_evaluate(args)
        else:
            cnn_commands.predict_image(args.model, args.image, args.device)
        return
    if args.command in ('external-prepare', 'cnn-pretrain'):
        from . import external as external_commands
        if args.command == 'external-prepare':
            external_commands.prepare_external(args)
        else:
            external_commands.run_pretrain(args)
        return
    if args.command == 'download':
        download(args.data, args.workers)
    elif args.command == 'prepare':
        prepare(args.data, args.out, args.seed, args.dhash_distance, args.groups)
    elif args.command == 'validate':
        rows = validate_manifest(args.manifest, args.data)
        print(f'Validated {len(rows)} rows; no group or exact-duplicate leakage.')
    else:
        from . import baseline as model_commands
        if args.command == 'training-env':
            model_commands.check_environment(args.out)
        elif args.command == 'baseline':
            model_commands.run_baseline(args)
        else:
            import json
            from pathlib import Path
            metadata = json.loads((Path(args.model) / 'metadata.json').read_text(encoding='utf-8'))
            if metadata.get('schema_version') in (2, 3, 4):
                from .inference import ImagePredictor, decode_image
                category = ImagePredictor(args.model, args.device).predict(decode_image(args.image))
                print(json.dumps({'image': args.image, 'predicted_category': category,
                                  'version': metadata['schema_version']}))
            elif metadata.get('schema_version') == 5:
                from .v5 import predict
                predict(args.model, args.image, args.device)
            else:
                model_commands.predict_image(args.model, args.image, args.device)


if __name__ == '__main__':
    main()
