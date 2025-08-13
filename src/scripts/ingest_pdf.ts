import fs from "fs";
import path from "path";
import pdf from "pdf-parse";
import { createClient } from "@supabase/supabase-js";
import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({
  apiKey: process.env.GOOGLE_GENERATIVE_AI_API_KEY!,
});

const supabase = createClient(
  process.env.SUPABASE_URL!,
  process.env.SUPABASE_SERVICE_KEY!
);

async function extractParagraphs(filePath: string) {
  if (!fs.existsSync(filePath)) {
    throw new Error(`❌ File not found: ${filePath}`);
  }

  const dataBuffer = fs.readFileSync(filePath);
  const pdfData = await pdf(dataBuffer);

  // Split text into larger paragraph chunks
  // First normalize the text by cleaning up excessive whitespace
  const normalizedText = pdfData.text
    .replace(/\r\n/g, "\n") // Normalize line endings
    .replace(/\n{3,}/g, "\n\n") // Replace multiple newlines with double newlines
    .replace(/[ \t]+/g, " ") // Replace multiple spaces/tabs with single space
    .trim();

  // Split only on double newlines (paragraph breaks) to get larger chunks
  const paragraphs = normalizedText
    .split(/\n\s*\n/)
    .map((para) => para.replace(/\n/g, " ").trim()) // Replace single newlines with spaces
    .filter((para) => para.length > 100); // Filter paragraphs that are too short

  // If paragraphs are still too small, combine adjacent ones
  const minChunkSize = 300; // Minimum characters per chunk
  const maxChunkSize = 1500; // Maximum characters per chunk
  const combinedParagraphs: string[] = [];

  let currentChunk = "";

  for (const para of paragraphs) {
    // If adding this paragraph would exceed max size, save current chunk and start new one
    if (
      currentChunk.length > 0 &&
      currentChunk.length + para.length > maxChunkSize
    ) {
      if (currentChunk.length >= minChunkSize) {
        combinedParagraphs.push(currentChunk.trim());
      }
      currentChunk = para;
    } else {
      // Add paragraph to current chunk
      currentChunk = currentChunk ? `${currentChunk} ${para}` : para;
    }
  }

  // Don't forget the last chunk
  if (currentChunk.length >= minChunkSize) {
    combinedParagraphs.push(currentChunk.trim());
  }

  return combinedParagraphs;
}

async function main() {
  const pdfDir = "/home/vaibhav/Downloads/bs";

  if (!fs.existsSync(pdfDir)) {
    console.error(`❌ PDF directory does not exist: ${pdfDir}`);
    process.exit(1);
  }

  const files = fs.readdirSync(pdfDir).filter((f) => f.endsWith(".pdf"));

  if (files.length === 0) {
    console.error(`⚠ No PDF files found in: ${pdfDir}`);
    process.exit(1);
  }

  for (const file of files) {
    const filePath = path.join(pdfDir, file);
    console.log(`📄 Processing: ${filePath}`);

    const paragraphs = await extractParagraphs(filePath);
    console.log(`📊 Found ${paragraphs.length} paragraphs in ${file}`);

    for (const paragraph of paragraphs) {
      try {
        const result = await ai.models.embedContent({
          model: "gemini-embedding-001",
          contents: paragraph,
          config: {
            outputDimensionality: 1536,
          },
        });

        // Check the structure of the result to get the embedding properly
        const emb = result.embeddings?.[0]?.values || result.embeddings?.values;

        if (!emb || !Array.isArray(emb) || emb.length === 0) {
          console.error(
            `❌ Failed to generate embedding for paragraph in ${file}`
          );
          console.error(
            "Embedding result structure:",
            JSON.stringify(result, null, 2)
          );
          continue;
        }

        const insertResult = await supabase.from("documents").insert({
          content: paragraph,
          metadata: { source: file },
          embedding: emb,
        });

        if (insertResult.error) {
          console.error(
            `❌ Failed to insert paragraph from ${file}:`,
            insertResult.error
          );
        }
      } catch (error) {
        console.error(`❌ Error processing paragraph from ${file}:`, error);
        continue;
      }
    }
    console.log(`✅ Finished: ${file}`);
  }

  console.log("🎉 All PDFs ingested.");
}

main().catch((err) => {
  console.error("💥 Error:", err);
  process.exit(1);
});
