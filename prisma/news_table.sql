-- Tabla News: la recopila NestJS (RSS) y Python la consume para features de ML.
-- Schema: quant_engine (ajustar si el DATABASE_URL usa otro schema).
CREATE TABLE IF NOT EXISTS quant_engine."News" (
  "id" SERIAL PRIMARY KEY,
  "title" TEXT NOT NULL,
  "source" TEXT NOT NULL,
  "url" TEXT,
  "publishedAt" TIMESTAMP(3) NOT NULL,
  "tag" TEXT NOT NULL,
  "score" INTEGER NOT NULL,
  "sentiment" TEXT NOT NULL,
  "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS "News_title_key" ON quant_engine."News"("title");
CREATE INDEX IF NOT EXISTS "News_publishedAt_idx" ON quant_engine."News"("publishedAt");
