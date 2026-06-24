PS D:\pr_audio_visual_sync> python app/scripts/smoke_audio.py "D:/path/to/short_english_clip.mp4" --model tiny
file not found: D:/path/to/short_english_clip.mp4
PS D:\pr_audio_visual_sync> python app/scripts/smoke_audio.py "C:\Users\pc\Downloads\Video\test_1.mp4" --model tiny
Transcribing (faster-whisper)...
  transcribe: queued (run 1)
config.json: 2.25kB [00:00, 1.49MB/s]
vocabulary.txt: 460kB [00:00, 2.69MB/s]
C:\Users\pc\AppData\Local\Programs\Python\Python312\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\pc\.cache\huggingface\hub\models--Systran--faster-whisper-tiny. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
tokenizer.json: 2.20MB [00:00, 5.07MB/s]
model.bin: 100%|████████████████████████████████████████████████████████████████████| 75.5M/75.5M [00:14<00:00, 5.05MB/s]
  -> 1 segments, language=en█████████████████████████████████████████████████▏       | 67.0M/75.5M [00:13<00:00, 334MB/s]
     [0.00-10.77] "Oh, come on, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late, you're late"
Aligning (whisperX CTC)...
  align: queued (run 2)
preprocessor_config.json: 100%|█████████████████████████████████████████████████████████████████| 159/159 [00:00<?, ?B/s]
C:\Users\pc\AppData\Local\Programs\Python\Python312\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\pc\.cache\huggingface\hub\models--facebook--wav2vec2-base-960h. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
tokenizer_config.json: 100%|████████████████████████████████████████████████████████████████████| 163/163 [00:00<?, ?B/s]
config.json: 1.60kB [00:00, 2.90MB/s]
vocab.json: 100%|███████████████████████████████████████████████████████████████████████████████| 291/291 [00:00<?, ?B/s]
special_tokens_map.json: 100%|████████████████████████████████████████████████████████████████| 85.0/85.0 [00:00<?, ?B/s]
model.safetensors: 100%|██████████████████████████████████████████████████████████████| 378M/378M [00:28<00:00, 13.3MB/s]
Some weights of Wav2Vec2ForCTC were not initialized from the model checkpoint at facebook/wav2vec2-base-960h and are newly initialized: ['wav2vec2.masked_spec_embed']
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.
  -> 77 word tokens, aligner=facebook/wav2vec2-base-960h
     [0.0-0.08] 'Oh,'  (score 0.333)
     [0.1-0.22] 'come'  (score 0.165)
     [0.24-0.32] 'on,'  (score 0.335)
     [0.34-0.46] "you're"  (score 0.084)
     [0.48-0.561] 'late,'  (score 0.181)
     [0.601-0.761] "you're"  (score 0.186)
     [0.781-0.861] 'late,'  (score 0.216)
     [0.881-1.021] "you're"  (score 0.083)
     [1.041-1.121] 'late,'  (score 0.03)
     [1.141-1.261] "you're"  (score 0.12)
     [1.281-1.401] 'late,'  (score 0.27)
     [1.421-1.541] "you're"  (score 0.087)
     [1.581-1.702] 'late,'  (score 0.518)
     [1.722-1.882] "you're"  (score 0.592)
     [1.902-2.002] 'late,'  (score 0.107)
     [2.022-2.142] "you're"  (score 0.004)
     [2.162-2.242] 'late,'  (score 0.025)
     [2.262-2.382] "you're"  (score 0.107)
     [2.402-2.482] 'late,'  (score 0.172)
     [2.522-2.642] "you're"  (score 0.168)
     [2.662-2.743] 'late,'  (score 0.002)
     [2.763-2.883] "you're"  (score 0.08)
     [2.903-3.003] 'late,'  (score 0.175)
     [3.023-3.143] "you're"  (score 0.089)
     [3.183-3.263] 'late,'  (score 0.001)

OK — full audio MVP loop ran on real models.
PS D:\pr_audio_visual_sync> python app/scripts/smoke_audio.py "C:\Users\pc\Downloads\Video\test.mp4" --model tiny  
Transcribing (faster-whisper)...
  transcribe: queued (run 1)
  -> 29 segments, language=en
     [0.00-2.60] "Sometimes, I feel like love doesn't actually exist."
     [2.60-7.31] "Just as far as I'm willing to bring tricks on people."
     [7.31-22.98] 'I love you.'
Aligning (whisperX CTC)...
  align: queued (run 2)
Some weights of Wav2Vec2ForCTC were not initialized from the model checkpoint at facebook/wav2vec2-base-960h and are newly initialized: ['wav2vec2.masked_spec_embed']
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.
  -> 176 word tokens, aligner=facebook/wav2vec2-base-960h
     [0.0-0.464] 'Sometimes,'  (score 0.785)
     [0.504-0.564] 'I'  (score 0.72)
     [0.605-0.746] 'feel'  (score 0.86)
     [0.766-0.907] 'like'  (score 0.815)
     [0.947-1.109] 'love'  (score 0.817)
     [1.129-1.391] "doesn't"  (score 0.734)
     [1.451-1.733] 'actually'  (score 0.823)
     [1.774-2.6] 'exist.'  (score 0.912)
     [2.6-5.206] 'Just'  (score 0.687)
     [5.266-5.366] 'as'  (score 0.78)
     [5.426-5.486] 'far'  (score 0.0)
     [5.506-5.546] 'as'  (score 0.0)
     [5.566-5.626] "I'm"  (score 0.104)
     [5.667-5.827] 'willing'  (score 0.209)
     [5.867-5.907] 'to'  (score 0.5)
     [5.947-6.168] 'bring'  (score 0.737)
     [6.208-6.428] 'tricks'  (score 0.975)
     [6.508-6.609] 'on'  (score 0.816)
     [6.649-7.31] 'people.'  (score 0.96)
     [7.31-12.633] 'I'  (score 0.988)
     [12.673-12.874] 'love'  (score 0.687)
     [12.894-22.98] 'you.'  (score 0.692)
     [22.98-23.47] 'Thank'  (score 0.903)
     [23.511-23.98] 'you.'  (score 0.763)
     [23.98-24.681] 'I'  (score 0.913)

OK — full audio MVP loop ran on real models.
PS D:\pr_audio_visual_sync> python app/scripts/smoke_audio.py "C:\Users\pc\Downloads\Video\test.mp4" --model base
Transcribing (faster-whisper)...
  transcribe: queued (run 1)
config.json: 2.31kB [00:00, 1.18MB/s]
vocabulary.txt: 0.00B [00:00, ?B/s]C:\Users\pc\AppData\Local\Programs\Python\Python312\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\pc\.cache\huggingface\hub\models--Systran--faster-whisper-base. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
vocabulary.txt: 460kB [00:00, 2.03MB/s]
tokenizer.json: 2.20MB [00:00, 5.64MB/s]
model.bin: 100%|██████████████████████████████████████████████████████████████████████| 145M/145M [01:12<00:00, 2.02MB/s]
  -> 21 segments, language=en                                                                 | 0.00/145M [00:00<?, ?B/s]
     [0.00-5.11] "Sometimes I feel like Glob doesn't actually exist."██████████████████| 145M/145M [01:12<00:00, 133MB/s]
     [5.11-7.11] "She's just farm homes playing tricks on people."
     [7.11-23.38] 'I love you.'
Aligning (whisperX CTC)...
  align: queued (run 2)
Some weights of Wav2Vec2ForCTC were not initialized from the model checkpoint at facebook/wav2vec2-base-960h and are newly initialized: ['wav2vec2.masked_spec_embed']
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.
  -> 161 word tokens, aligner=facebook/wav2vec2-base-960h
     [0.0-0.461] 'Sometimes'  (score 0.802)
     [0.501-0.561] 'I'  (score 0.785)
     [0.601-0.721] 'feel'  (score 0.976)
     [0.741-0.882] 'like'  (score 0.707)
     [0.902-1.102] 'Glob'  (score 0.733)
     [1.122-1.383] "doesn't"  (score 0.624)
     [1.443-1.703] 'actually'  (score 0.896)
     [1.763-5.11] 'exist.'  (score 0.734)
     [5.11-5.231] "She's"  (score 0.101)
     [5.251-5.373] 'just'  (score 0.437)
     [5.413-5.676] 'farm'  (score 0.619)
     [5.696-5.898] 'homes'  (score 0.64)
     [5.938-6.181] 'playing'  (score 0.75)
     [6.221-6.443] 'tricks'  (score 0.883)
     [6.524-6.605] 'on'  (score 0.86)
     [6.666-7.11] 'people.'  (score 0.937)
     [7.11-12.613] 'I'  (score 0.995)
     [12.673-12.874] 'love'  (score 0.827)
     [12.914-23.38] 'you.'  (score 0.808)
     [23.38-23.802] 'Thank'  (score 0.747)
     [24.446-25.09] 'you.'  (score 0.787)
     [42.42-42.624] 'Yeah,'  (score 0.536)
     [42.644-42.808] 'baby,'  (score 0.492)
     [42.828-42.951] "I'm"  (score 0.651)
     [42.991-43.42] 'here.'  (score 0.626)

OK — full audio MVP loop ran on real models.
PS D:\pr_audio_visual_sync> python app/scripts/smoke_audio.py "C:\Users\pc\Downloads\Video\test.mp4" --model base
Transcribing (faster-whisper)...
  transcribe: queued (run 1)
  -> 21 segments, language=en
     [0.00-5.11] "Sometimes I feel like Glob doesn't actually exist."
     [5.11-7.11] "She's just farm homes playing tricks on people."
     [7.11-23.38] 'I love you.'
Aligning (whisperX CTC)...
  align: queued (run 2)
Some weights of Wav2Vec2ForCTC were not initialized from the model checkpoint at facebook/wav2vec2-base-960h and are newly initialized: ['wav2vec2.masked_spec_embed']
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.
  -> 161 word tokens, aligner=facebook/wav2vec2-base-960h
     [0.0-0.461] 'Sometimes'  (score 0.802)
     [0.501-0.561] 'I'  (score 0.785)
     [0.601-0.721] 'feel'  (score 0.976)
     [0.741-0.882] 'like'  (score 0.707)
     [0.902-1.102] 'Glob'  (score 0.733)
     [1.122-1.383] "doesn't"  (score 0.624)
     [1.443-1.703] 'actually'  (score 0.896)
     [1.763-5.11] 'exist.'  (score 0.734)
     [5.11-5.231] "She's"  (score 0.101)
     [5.251-5.373] 'just'  (score 0.437)
     [5.413-5.676] 'farm'  (score 0.619)
     [5.696-5.898] 'homes'  (score 0.64)
     [5.938-6.181] 'playing'  (score 0.75)
     [6.221-6.443] 'tricks'  (score 0.883)
     [6.524-6.605] 'on'  (score 0.86)
     [6.666-7.11] 'people.'  (score 0.937)
     [7.11-12.613] 'I'  (score 0.995)
     [12.673-12.874] 'love'  (score 0.827)
     [12.914-23.38] 'you.'  (score 0.808)
     [23.38-23.802] 'Thank'  (score 0.747)
     [24.446-25.09] 'you.'  (score 0.787)
     [42.42-42.624] 'Yeah,'  (score 0.536)
     [42.644-42.808] 'baby,'  (score 0.492)
     [42.828-42.951] "I'm"  (score 0.651)
     [42.991-43.42] 'here.'  (score 0.626)

OK — full audio MVP loop ran on real models.
PS D:\pr_audio_visual_sync> python app/scripts/smoke_audio.py "C:\Users\pc\Downloads\Video\testAMHA.wav" --language am
Transcribing (faster-whisper)...
  transcribe: queued (run 1)
  -> 2 segments, language=am
     [0.00-31.09] 'ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ �'
     [31.09-45.20] 'ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ ὁ �'
Aligning (whisperX CTC)...
  align: queued (run 2)
preprocessor_config.json: 100%|█████████████████████████████████████████████████████████████████| 254/254 [00:00<?, ?B/s]
C:\Users\pc\AppData\Local\Programs\Python\Python312\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\pc\.cache\huggingface\hub\models--agkphysics--wav2vec2-large-xlsr-53-amharic. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
tokenizer_config.json: 100%|████████████████████████████████████████████████████████████████████| 333/333 [00:00<?, ?B/s]
vocab.json: 3.17kB [00:00, ?B/s]
special_tokens_map.json: 100%|████████████████████████████████████████████████████████████████| 96.0/96.0 [00:00<?, ?B/s]
config.json: 2.26kB [00:00, ?B/s]
model.safetensors: 100%|████████████████████████████████████████████████████████████| 1.26G/1.26G [02:01<00:00, 10.4MB/s]
  -> 149 word tokens, aligner=agkphysics/wav2vec2-large-xlsr-53-amharic
     [0.0-0.415] 'ὁ'  (score 0.0)
     [0.415-0.829] 'ὁ'  (score 0.0)
     [0.829-1.244] 'ὁ'  (score 0.0)
     [1.244-1.658] 'ὁ'  (score 0.0)
     [1.658-2.073] 'ὁ'  (score 0.0)
     [2.073-2.487] 'ὁ'  (score 0.0)
     [2.487-2.902] 'ὁ'  (score 0.0)
     [2.902-3.316] 'ὁ'  (score 0.0)
     [3.316-3.731] 'ὁ'  (score 0.0)
     [3.731-4.145] 'ὁ'  (score 0.0)
     [4.145-4.56] 'ὁ'  (score 0.0)
     [4.56-4.974] 'ὁ'  (score 0.0)
     [4.974-5.389] 'ὁ'  (score 0.0)
     [5.389-5.803] 'ὁ'  (score 0.0)
     [5.803-6.218] 'ὁ'  (score 0.0)
     [6.218-6.633] 'ὁ'  (score 0.0)
     [6.633-7.047] 'ὁ'  (score 0.0)
     [7.047-7.462] 'ὁ'  (score 0.0)
     [7.462-7.876] 'ὁ'  (score 0.0)
     [7.876-8.291] 'ὁ'  (score 0.0)
     [8.291-8.705] 'ὁ'  (score 0.0)
     [8.705-9.12] 'ὁ'  (score 0.0)
     [9.12-9.534] 'ὁ'  (score 0.0)
     [9.534-9.949] 'ὁ'  (score 0.0)
     [9.949-10.363] 'ὁ'  (score 0.0)

OK — full audio MVP loop ran on real models.
PS D:\pr_audio_visual_sync> 