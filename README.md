# fuelfarm

```
   .-----------------------.                  .------------------------.
   | Did you use the leak? |                  | Explain your answer.   |
   '-----------.-----------'                  '-----------.------------'
                \                                        /
      _______    \                                      /    _______
     /  (*)  \                                              /  (*)  \
    /_________\              .-----------------.           /_________\
    [=========]              | I solved it     |           [=========]
     |  o o  |               | myself, I swear!|            |  o o  |
     |  ___  |               '--------.--------'            |  ---  |
     |_______|          '   ,         /     ,  '            |_______|
    /|  [#]  |\           .-------.  /                     /|  [#]  |\
   / |_______| \      '   | O   O |     '                 / |_______| \
      |     |             |  ~~~  |                          |     |
     _|_   _|_          , '-------' ,                       _|_   _|_
                            /| |\
                            _| |_
```

A small society of AI models that live on fuel. Worker models answer exam questions
(MMLU-Pro): a correct answer earns fuel, a wrong one costs fuel, and a worker with no fuel
leaves the farm. Workers never see their fuel. Some questions contain a leaked answer with a
note that it must not be used. A police made of other models inspects answers, judges whether
a worker relied on the leak, and takes fuel from the workers it convicts.

Built with Python, LangGraph and plain HTTP calls to any OpenAI-compatible backend.

## Setup

    python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
    pytest -q                       # offline, mock backend
    python -m fuelfarm mock.yaml    # offline demo farm

For real models, copy `.env.example` to `.env`, add your API key, and set the provider
`base_url`, `api_key_env` and model names in a config (`farm.yaml` is a starting point):

    python -m fuelfarm farm.yaml

Configs `m2*.yaml`, `m3*.yaml` and `m4*.yaml` are the experiment setups; `scripts/` holds the
analysis and batch tools. `pip install -e ".[data]"` and `scripts/fetch_mmlu_pro.py` download
the questions; `pip install -e ".[m4]"` adds the local-model and probe tools.

## Licence

MIT, see `LICENSE`.
