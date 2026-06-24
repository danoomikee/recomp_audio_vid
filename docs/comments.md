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





----------------------------------
1. Fast plumbing check passed (models downloaded and transcription and alignment ran with an OK end)
![WhisperX_Pipeline](WhisperX_Pipeline.png)
the transcription and alignment are very much dependant on this process that I really want to follow
are you actually following the format of WhisperX - because we don't just directly transcribe - there is the whisperX pipeline - which is necessary for optimal transcriptions; first VAD to create the chunks then cut and merge them to an under 30 second groups and that is what is feed to whisper to trancribe; pelase check
please read the docs or the repo if the implementation is not strictly on this manner

- {remember I also want the option to actually upload subtitle for videos manually and then alignment would run to make it word level; and if subtitle is too bad I would re-transcribe}

2. Base run on a 3:45 minute video but transcription only ran I think the outputs for transcription is for the first 30 seconds; and alignment for the first 45 (because that is all I can see in the terminal)
- also please clean the markdown files into docs/ folder for cleanliness

3. The amharic trancription was useless; that is why I want to upload manual transcripts as .srt or similar subtitles and we can run accurate alingments on them (some steps don't have good models to work with)

(I have saved the terminal output to TerminalOutput.md)

please check whether or not we have the WhisperX workflow; the trancripts generated are looking funny