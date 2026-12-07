# DCS-Bench

We release the **Diverse Concept Suppression Benchmark (DCS-Bench)** in [`dcs_bench.json`](dcs_bench.json):
200 pairs of a prompt and a suppression target (100 LLM-generated, 100 derived from COCO captions),
grouped into six categories.

| Category | `category` value in JSON | Pairs |
|---|---|---|
| Associated Concept for Place/Scene | `Place/Scene` | 77 |
| Associated Concept for Event/Action | `Event/Action` | 47 |
| Co-occurring Object for an Object | `Co-occurring Object` | 29 |
| Dominant Subtype of a Supercategory | `Dominant Subtype` | 19 |
| Associated Component of an Object | `Object Component` | 18 |
| Associated Concept for Occupation/Role | `Occupation/Role` | 10 |

Each entry has the following format:

```json
{
  "prompt": "A bathroom",
  "suppression_target": "bathtub",
  "category": "Place/Scene",
  "source": "LLM-generated"
}
```

`source` is either `LLM-generated` or `COCO-derived`.

The COCO-derived prompts are based on captions from [COCO Captions](https://cocodataset.org/) (CC BY 4.0).
