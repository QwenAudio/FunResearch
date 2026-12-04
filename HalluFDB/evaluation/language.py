"""Dataset language is independent of native model prompts and audio clocks."""

LANGUAGES = ('en', 'zh')
ASR_LANGUAGES = {'en': 'English', 'zh': 'Chinese'}


def language_code(value='en'):
    aliases = {'en': 'en', 'en-us': 'en', 'english': 'en',
               'zh': 'zh', 'zh-cn': 'zh', 'chinese': 'zh'}
    try:
        return aliases[value.lower()]
    except (AttributeError, KeyError):
        raise ValueError('Unsupported dataset language: '+str(value)) from None


def manifest_language(manifest, expected=None):
    if not isinstance(manifest.get('items'), list):
        raise ValueError('Expected an evaluation snapshot; prepare the source dataset first')
    # Existing English snapshots intentionally retain their original fingerprints.
    declared = next((item['language'] for item in manifest['items'] if 'language' in item), 'en')
    language = language_code(manifest.get('language', declared))
    if expected is not None and language != language_code(expected):
        raise ValueError(f'Dataset language is {language}, but --language is {expected}; use a separate --data directory')
    for item in manifest['items']:
        if language_code(item.get('language', language)) != language:
            raise ValueError('Mixed dataset languages: '+item['id'])
    return language
