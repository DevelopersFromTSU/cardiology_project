/**
 * Сборка файлов экспорта в мок-режиме. В реальном режиме файл формирует бэкенд,
 * а фронт только скачивает blob. Структура одна: заголовок, дата, тезисы, под каждым — цитаты.
 */
import type { DraftStatement, ExportFormat } from '../types';

export interface ExportReport {
  title: string;
  date: string;
  statements: DraftStatement[];
}

const VERDICT: Record<string, string> = { correct: 'верно', error: 'ошибка' };

function citeLine(c: DraftStatement['citations'][number]): string {
  const clause = c.clause ? `, п. ${c.clause}` : '';
  return `${c.documentTitle}, стр. ${c.page}${clause}`;
}

function reportToText(r: ExportReport): string {
  const out: string[] = [r.title, `Дата: ${r.date}`, ''];
  if (r.statements.length === 0) out.push('Черновик отсутствует.');
  r.statements.forEach((s, i) => {
    out.push(`${i + 1}. ${s.text}`);
    if (s.feedback) {
      const tags = s.feedback.tags.length ? ` (${s.feedback.tags.join(', ')})` : '';
      out.push(`   Разметка: ${VERDICT[s.feedback.verdict]}${tags}`);
      if (s.feedback.comment) out.push(`   Комментарий: ${s.feedback.comment}`);
    }
    if (s.citations.length === 0) out.push('   Цитаты: нет');
    s.citations.forEach((c) => {
      out.push(`   — ${citeLine(c)}`);
      out.push(`     «${c.quote}»`);
    });
    out.push('');
  });
  return out.join('\n');
}

export async function buildExport(reports: ExportReport[], format: ExportFormat): Promise<Blob> {
  if (format === 'txt') {
    const text = reports.map(reportToText).join('\n' + '='.repeat(60) + '\n\n');
    return new Blob(['﻿' + text], { type: 'text/plain;charset=utf-8' });
  }
  const { Document, Packer, Paragraph, HeadingLevel, TextRun, PageBreak } = await import('docx');
  const children: InstanceType<typeof Paragraph>[] = [];
  reports.forEach((r, ri) => {
    if (ri > 0) children.push(new Paragraph({ children: [new PageBreak()] }));
    children.push(new Paragraph({ text: r.title, heading: HeadingLevel.HEADING_1 }));
    children.push(new Paragraph({ children: [new TextRun({ text: `Дата: ${r.date}`, italics: true })] }));
    if (r.statements.length === 0) children.push(new Paragraph('Черновик отсутствует.'));
    r.statements.forEach((s, i) => {
      children.push(
        new Paragraph({
          spacing: { before: 240 },
          children: [new TextRun({ text: `${i + 1}. `, bold: true }), new TextRun(s.text)],
        }),
      );
      if (s.feedback) {
        const tags = s.feedback.tags.length ? ` (${s.feedback.tags.join(', ')})` : '';
        children.push(
          new Paragraph({
            indent: { left: 360 },
            children: [new TextRun({ text: `Разметка: ${VERDICT[s.feedback.verdict]}${tags}`, italics: true })],
          }),
        );
        if (s.feedback.comment)
          children.push(new Paragraph({ indent: { left: 360 }, text: `Комментарий: ${s.feedback.comment}` }));
      }
      if (s.citations.length === 0)
        children.push(new Paragraph({ indent: { left: 360 }, text: 'Цитаты: нет' }));
      s.citations.forEach((c) => {
        children.push(
          new Paragraph({
            indent: { left: 360 },
            children: [new TextRun({ text: citeLine(c), bold: true })],
          }),
        );
        children.push(
          new Paragraph({ indent: { left: 720 }, children: [new TextRun({ text: `«${c.quote}»`, italics: true })] }),
        );
      });
    });
  });
  const doc = new Document({
    styles: { default: { document: { run: { font: 'Times New Roman', size: 24 } } } },
    sections: [{ children }],
  });
  return Packer.toBlob(doc);
}
