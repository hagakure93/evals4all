// Colecciones de contenidos de la web.
//
// - docs: las páginas de src/content/docs/ (Starlight).
// - metrics: las fichas de metadatos de metrics/<id>.yaml, en la raíz del repositorio.
//   Alimentan la tarjeta resumen de cada ficha (D-062). Python valida el esquema completo
//   (evals4all/metric_sheet.py); aquí solo se declaran los campos que usa la web.
import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';
import { docsLoader } from '@astrojs/starlight/loaders';
import { docsSchema } from '@astrojs/starlight/schema';

const text = z.record(z.string(), z.string()); // { es: '…', en: '…' }

const metrics = defineCollection({
	loader: glob({ pattern: '*.yaml', base: '../metrics' }),
	// Las fichas conceptuales (kind: concept) solo tienen family, name, tagline y summary.
	schema: z.object({
		kind: z.enum(['metric', 'concept']).default('metric'),
		family: z.string(),
		name: text,
		tagline: text,
		summary: text,
		formula: text.optional(),
		underlying: z.string().nullable().optional(),
		inputs: z.array(z.string()).optional(),
		needs: z.array(z.string()).optional(),
		range: z.tuple([z.number().nullable(), z.number().nullable()]).optional(),
		higher_is_better: z.boolean().optional(),
		reference_free: z.boolean().optional(),
		detects: text.optional(),
		misses: text.optional(),
		notebook: z.string().optional(),
		simulated: z.boolean().optional(), // el juez LLM del laboratorio está simulado
		tools: z.array(z.string()).optional(),
		relations: z
			.object({ confused_with: z.array(z.string()).optional(), complements: z.array(z.string()).optional() })
			.optional(),
	}),
});

export const collections = {
	docs: defineCollection({ loader: docsLoader(), schema: docsSchema() }),
	metrics,
};
