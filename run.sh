### testing tutorials

python3.10 -m venv prod_distrops_venv310

pip install distrops

distrops train --config_path config/train_config.yml

## build documentation
mkdocs build --strict

## serve documentaion
mkdocs serve

## dry run of version bumping
semantic-release -vv --noop version --print