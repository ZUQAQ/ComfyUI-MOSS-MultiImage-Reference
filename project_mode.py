from dataclasses import replace

SIMPLE_MODE = "简略模式"
EXPERIMENTAL_MODE = "实验性模式"
SUBJECT = "主体"


def subject_name(names):
    names = set(names)
    for name in (SUBJECT, "角色"):
        if name in names:
            return name
    if len(names) == 1:
        return next(iter(names))
    raise ValueError("这个预设没有明确的主体。请选择含「主体」或「角色」的预设，或用简略模式重新提取。")


def subject_preset(preset):
    original = subject_name(source.name for source in preset.sources)
    return replace(preset, sources=tuple(replace(source, name=SUBJECT)
                                         for source in preset.sources if source.name == original)), original
