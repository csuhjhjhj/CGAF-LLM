# Data

This lightweight paper repository does not commit processed dataset pickle files or raw datasets.

Place processed files at:

```text
data/<dataset>/processed_data.pkl
```

where `<dataset>` is one of:

- `ml100k`
- `ml1m`
- `lastfm`
- `beauty`

Each pickle is expected to contain:

```text
train, valid, test, item_texts, num_users, num_items
```

MovieLens preprocessing utilities are provided in `prepare_movielens.py`. Last.fm and Amazon Beauty filtering utilities are provided in `refilter_lastfm.py` and `data_filter_5core.py`.
