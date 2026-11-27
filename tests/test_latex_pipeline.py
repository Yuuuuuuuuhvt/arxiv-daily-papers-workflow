from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from datetime import datetime, timezone

import pytest
from PIL import Image
from pypdf import PdfWriter

from src import deep_research, latex_source
from src.models import ArxivPaper, ModelCompletion


def test_latex_payload_keeps_body_captions_and_every_image(monkeypatch, tmp_path):
    day = datetime(2026, 11, 5, tzinfo=timezone.utc)
    paper = ArxivPaper('sample', 2, 'Synthetic', 'Abstract', [], [], 'cs.RO', day, day, '', '')
    figures = []
    for name, color in [('method', 'red'), ('results', 'blue')]:
        path = tmp_path / f'{name}.png'
        Image.new('RGB', (20, 15), color).save(path)
        figures.append(latex_source.SourceFigure(path, name, name + ' caption'))
    async def prepare(*args):
        return latex_source.LatexSource('Main formula $x_1$\nAppendix final evidence', figures, {})
    calls = []
    async def inspect(**kwargs):
        calls.append(kwargs)
        content = kwargs['messages'][1]['content']
        assert 'Appendix final evidence' in content[0]['text']
        for i, figure in enumerate(figures):
            assert figure.caption in content[1 + 2*i]['text']
            image = base64.b64decode(content[2 + 2*i]['image_url']['url'].split(',')[1])
            assert image == figure.path.read_bytes()
        assert kwargs['stream'] is True and 'plugins' not in kwargs
        return ModelCompletion('Verified complete synthetic input', 'vision-model')
    monkeypatch.setattr(latex_source, 'prepare_latex_source', prepare)
    monkeypatch.setattr(deep_research, 'complete_llm', inspect)
    result = asyncio.run(deep_research.generate_deep_research(
        paper, {'model_id': 'test'}, 'test', source_config={'storage_dir':str(tmp_path / 'cache')}))
    assert result.startswith('> 输入依据：LaTeX') and len(calls) == 1
    manifest = json.loads((tmp_path / 'cache/inputs/samplev2.json').read_text())
    assert manifest['image_count'] == 2 and manifest['version'] == 2
    assert manifest['status'] == 'response_received'
    monkeypatch.setattr(deep_research, '_MAX_MULTIMODAL_BYTES', 1)
    with pytest.raises(ValueError, match='no content was truncated'):
        asyncio.run(deep_research.generate_deep_research(
            paper, {'model_id':'test'}, 'test', source_config={'storage_dir':str(tmp_path / 'cache')}))
    assert len(calls) == 1


def test_pdf_fallback_keeps_all_pages_and_checks_version(monkeypatch, tmp_path):
    day = datetime(2026, 11, 5, tzinfo=timezone.utc)
    paper = ArxivPaper('sample', 2, 'Synthetic', 'Abstract', [], [], 'cs.RO', day, day, '', '')
    pdf = tmp_path / 'sample.pdf'
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.add_blank_page(120, 100)
    writer.write(pdf)
    sidecar = pdf.with_suffix('.pdf.json')
    def version_record(version):
        sidecar.write_text(json.dumps({'version':version, 'sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()}))
    version_record(2)
    async def unavailable(*args):
        raise latex_source.SourceUnavailable('Missing referenced figure')
    calls = []
    async def inspect(**kwargs):
        calls.append(kwargs)
        assert sum(p['type']=='image_url' for p in kwargs['messages'][1]['content']) == 2
        return ModelCompletion('PDF visual analysis', 'vision-model')
    monkeypatch.setattr(latex_source, 'prepare_latex_source', unavailable)
    monkeypatch.setattr(deep_research, 'complete_llm', inspect)
    async def run():
        return await deep_research.generate_deep_research(paper, {'model_id':'test'}, 'test',
            pdf_config={'storage_dir':str(tmp_path)}, source_config={'storage_dir':str(tmp_path/'cache')})
    assert 'PDF 全部页面图像' in asyncio.run(run())
    version_record(1)
    with pytest.raises(FileNotFoundError, match='version-verified'):
        asyncio.run(run())
    assert len(calls)==1


def test_oversized_input_is_read_in_segments_then_synthesized(monkeypatch, tmp_path):
    from src import figure_input
    day = datetime(2026, 11, 5, tzinfo=timezone.utc)
    paper = ArxivPaper('sample', 2, 'Synthetic', 'Abstract', [], [], 'cs.RO', day, day, '', '')
    figures = []
    for name, color in [('method', 'red'), ('results', 'blue'), ('ablation', 'green'), ('failure', 'black')]:
        path = tmp_path / f'{name}.png'
        Image.new('RGB', (20, 15), color).save(path)
        figures.append(latex_source.SourceFigure(path, name, name + ' caption'))
    async def prepare(*args):
        return latex_source.LatexSource('Complete body text', figures, {})
    calls = []
    async def answer(**kwargs):
        calls.append(kwargs)
        user = kwargs['messages'][1]['content']
        if isinstance(user, list):
            assert 'Complete body text' in user[0]['text']
            records = ' and '.join(p['text'].split('\n')[1] for p in user[1:] if p['type'] == 'text')
            return ModelCompletion('saw ' + records, 'vision-model')
        return ModelCompletion('Final report', 'synthesis-model')
    monkeypatch.setattr(latex_source, 'prepare_latex_source', prepare)
    monkeypatch.setattr(deep_research, 'complete_llm', answer)
    # Three 300-pixel images fill one request, so four images need two requests.
    # They are shared evenly as two and two, not filled as three and one.
    monkeypatch.setattr(figure_input, 'DEFAULT_MAX_TOTAL_PIXELS', 900)
    result = asyncio.run(deep_research.generate_deep_research(
        paper, {'model_id': 'test'}, 'test', source_config={'storage_dir': str(tmp_path / 'cache'), 'max_segments': 2}))
    assert result.startswith('> 输入依据：LaTeX 正文与引用图片，4 张图像，分 2 段阅读，') and result.endswith('Final report')
    assert '> 生成模型：`synthesis-model`' in result and 'vision-model' not in result
    assert [sum(p['type'] == 'image_url' for p in call['messages'][1]['content']) for call in calls[:2]] == [2, 2]
    synthesis = calls[2]['messages'][1]['content']
    assert len(calls) == 3 and 'Complete body text' in synthesis
    assert 'saw 引用：method' in synthesis and 'saw 引用：ablation' in synthesis and '引用：failure' in synthesis
    manifest = json.loads((tmp_path / 'cache/inputs/samplev2.json').read_text())
    assert manifest['segment_image_counts'] == [2, 2] and manifest['status'] == 'response_received'
    # An even share would put the last two images, 1000 pixels, in one request
    # over the 900-pixel limit, so the split that fills each request is kept.
    uneven = [([{'type': 'text', 'text': str(pixels)}], 10, pixels) for pixels in (100, 700, 800, 200)]
    assert [len(parts) for parts, _ in deep_research._pack_segments(0, uneven, 900)] == [2, 1, 1]
    assert deep_research._pack_segments(7, [], 900) == [([], 7)]
    images = [([{"type": "text", "text": str(i)}], 5, 100) for i in range(3)]
    segments = deep_research._pack_segments(5, images, 900, max_bytes=15)
    assert sorted(size for _, size in segments) == [10, 15]
    assert [part["text"] for parts, _ in segments for part in parts] == ["0", "1", "2"]
