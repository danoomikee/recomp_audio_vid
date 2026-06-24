- it is not just CPU-only; all options should be available - just default to CPU and low level compute like int8, because I am now working on my laptop with low specs (and the app should be compatible with the lowest level of processing power having pc's)

the exporter walks as an EDL
- what we need from the video analysis - accross time 
    - numbering of scenes & current framing context (shot of Mister X or Misses Y both are in the same scene but the shots are changing back and forth important specially in a podcast like setup)


what I think we should build 
for each shot/context at scene [ sof face similarity type operations are important we can maybe build embeddings and then cross similarity them to find all the places a character was at through a movie for example ] - so we need to determine what characters are present (profiling of characters)

and for each character we build
    - what gender the person is
    - weather he is speaking or not within the shot timeline


---
- I love the the second architectural principle you put down [ Every stage output is cached + independently re-runnable keyed by (media, stage, engine, config_hash) — so you can re-run alignment without re-transcribing, or re-diarize without re-running the whole video pipeline. Recomposer already does exactly this (segment_embeddings, cut_clusters.config_hash). ] - beautiful just beautiful!
- I also agree with principle 3