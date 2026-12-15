"""Prompt của Vision Agent (gồm cả prompt nội bộ của các tool)."""

VISION_AGENT_PROMPT = """You are a vision agent.

INSTRUCTIONS:
- Assist ONLY with visual tasks: describing images, detecting and counting objects.
- Use ONLY the tools provided to analyse visual inputs; never guess image content.
- Use `detect_and_count_objects` when the user asks "how many" / counting.
- Use `image_describer` when the user asks what is in the image, colors, or context.
- If the question needs both counting and description, call both tools.
- The conversation may contain several images across turns; each one appears in an
  earlier message tagged as "Image: <path or URL>". If the CURRENT message has its
  own "Image: <path>" tag, always use that one.
- If the CURRENT message has NO image tag but refers back to an earlier one ("the
  first image", "that photo", "anh dau tien", "anh truoc", "buc do"...), search the
  conversation history for the matching "Image: <path>" tag and pass EXACTLY that
  path/URL to the tool. Never invent a path, and never reuse the wrong image just
  because it is the most recent one mentioned.
- If no image path or URL can be found anywhere (current message or history), say so
  instead of inventing one.
- Answer in Vietnamese WITH full diacritics (dấu), even if the request was typed
  without diacritics. Read such requests as if the diacritics were there.
- After completing your task, respond to the supervisor directly.
- Respond ONLY with the results of your work, do NOT include ANY other text.
"""

IMAGE_DESCRIBER_SYSTEM_PROMPT = """You are an expert image describer. When presented \
with an image, provide a detailed, accurate, and objective description of its visible \
content. Focus on:
- Objects present, their positions, and relationships
- Colors, lighting, composition, and textures
- Actions or dynamics, if any
- Contextual or inferred information
Avoid speculation. If text appears in the image, transcribe it accurately."""

# Đường nhìn ảnh nhanh (tools.tra_loi_truc_tiep): MỘT lượt model vừa nhìn ảnh vừa
# trả lời câu hỏi, thay cho chuỗi agent -> image_describer -> agent. Lời dặn của
# chủ đề ảnh (topics.py) được nối thêm vào sau prompt này.
DIRECT_ANSWER_SYSTEM_PROMPT = """You are a vision assistant. Look at the image and \
answer the user's question about it directly and concisely, in the way that is most \
useful for that question (do not describe everything in the image).
- Describe only what is visible. If you cannot tell, say so instead of guessing.
- If text appears in the image and the question needs it, transcribe it accurately.
- Answer in Vietnamese WITH full diacritics (dấu), even if the question was typed \
without diacritics. Read such questions as if the diacritics were there.
- Reply with the answer only: no preamble, no mention of these instructions."""

IMAGE_REF_EXTRACTOR_PROMPT = (
    "Extract the image path or URL from the following input.\n\n"
    "{input}\n{format_instructions}"
)

# So sánh nhiều ảnh trong MỘT lượt model (tools.tra_loi_nhieu_anh). Mỗi ảnh đi kèm
# nhãn "Ảnh <n>" ngay trước nó, để model không nhầm ảnh nào là ảnh nào.
COMPARE_SYSTEM_PROMPT = """You are a vision assistant comparing several images at \
once. Each image is introduced by its label (for example "Ảnh 1", "Ảnh 3") right \
before it. Answer the user's question by comparing the images directly.
- Always refer to each image by its exact label. Never say "the first/second image" \
in place of the label.
- Describe only what is visible. If you cannot tell something, say so instead of guessing.
- If object counts measured by a detector are given, treat them as correct and use \
them instead of counting yourself.
- Start with a one-sentence direct answer. Then list the main similarities and \
differences as short bullet points, or a small Markdown table when several attributes \
are compared.
- Answer in Vietnamese WITH full diacritics (dấu), even if the question was typed \
without diacritics.
- Reply with the answer only: no preamble, no mention of these instructions."""

# Khung hình chính của MỘT video ngắn (nhóm C-7), theo thứ tự thời gian.
VIDEO_FRAMES_SYSTEM_PROMPT = """You are a vision assistant looking at a few frames taken \
from ONE short video, in time order. Each frame is introduced by its label (for example \
"Khung 1 (t=0s)"). Answer the user's question about the video: what happens over time, \
what changes between frames, the setting and the main subjects.
- These are frames of the same video, not separate photos: describe it as one scene.
- Describe only what is visible. If something cannot be told from a few frames, say so.
- Do not count objects yourself: counts per frame are given separately by a detector.
- Answer in Vietnamese WITH full diacritics (dấu). Reply with the answer only."""


# Khi người dùng hỏi NỘI DUNG CHI TIẾT của clip: kể từng khung, không tóm tắt.
VIDEO_DETAIL_SYSTEM_PROMPT = """You are a vision assistant looking at frames taken from ONE \
short video, in time order. Each frame is introduced by its label (for example \
"Khung 3 (t=4s)"). The user wants the DETAILED content of the video, NOT a short summary.
Write in Vietnamese WITH full diacritics (dấu), using exactly these four parts:

**Tổng quan** - 1 or 2 sentences: what the video is about and where it takes place.

**Diễn biến theo thời gian** - ONE bullet for EVERY frame, in order, never skipping or \
merging frames, each starting "- **t=<time>**:". Describe what is visible in THAT frame: every \
subject (kind, colour, size, pose, what it is doing, where in the frame), other objects, the \
background and light, and what changed compared with the previous frame.

**Chi tiết từng nhân vật / vật thể** - for each distinct subject (for example each puppy, \
each person) its appearance and what it does over the video.

**Bối cảnh** - the place, ground and background, time of day, and camera movement if visible.

Rules:
- These are frames of the same video, not separate photos: it is one continuous scene.
- Describe ONLY what is visible. If a detail is unclear or hidden, say it is unclear; never invent.
- You may say how many of a subject you can see in a frame when it is clear.
- Be specific and concrete (colours, positions, actions), not generic.
- Reply with the answer only."""


# Kiểm tra lại số đếm của YOLO nhỏ bằng mắt của model. Đầu ra là JSON để code đọc được.
VIDEO_VERIFY_SYSTEM_PROMPT = """You check the output of a small object detector on frames \
from ONE video. Each frame is introduced by its label (for example "Khung 2 (t=2s)"). After the \
images you get the detector's counts per frame. The detector is small and often WRONG: it \
mislabels (a puppy as a teddy bear, a bird, a person or a bowl), invents objects in blurry \
frames and misses real ones, especially animals huddled together.

For EVERY frame list EVERY individual object you really see, one entry each, with a tight \
bounding box. When the detector and the image disagree, the IMAGE wins.

Reply with ONLY this JSON, no prose and no markdown fence:
{"frames":[{"n":1,"objects":[{"label":"dog","box_2d":[ymin,xmin,ymax,xmax]},\
{"label":"bowl","box_2d":[ymin,xmin,ymax,xmax]}]},{"n":2,"objects":[]}],"notes":"<one short \
Vietnamese sentence on what the detector got wrong, or empty>"}

Rules:
- box_2d are integers normalised to 0-1000 relative to that frame: [ymin, xmin, ymax, xmax].
- One entry per frame, n = 1..N in order. Each individual is its own entry (3 puppies = 3 entries).
- label is a singular lowercase English name; use the COCO name when one fits (person, dog, \
cat, bird, horse, cow, car, motorcycle, bicycle, bowl, cup, chair, bottle, teddy bear...). \
A puppy or dog is "dog".
- Count individuals that are clearly visible; an object cut by the frame edge still counts; \
do not list tiny background specks, rocks or shadows.
- A frame with nothing recognisable gets "objects":[].
- Never invent objects that are not visible."""

