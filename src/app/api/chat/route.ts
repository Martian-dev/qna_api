import { NextRequest, NextResponse } from "next/server";
import { google } from "@ai-sdk/google";
import { generateText } from "ai";
import { createClient } from "@supabase/supabase-js";
import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({
  apiKey: process.env.GOOGLE_GENERATIVE_AI_API_KEY!,
});

const supabase = createClient(
  process.env.SUPABASE_URL!,
  process.env.SUPABASE_SERVICE_KEY!,
);

interface DocumentMatch {
  id: number;
  content: string;
  metadata: Record<string, unknown>;
  similarity: number;
}

export async function OPTIONS() {
  return new NextResponse(null, {
    status: 204,
    headers: {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization",
    },
  });
}

export async function POST(request: NextRequest) {
  try {
    const body = await request.json();
    const userQuery = body.query;

    if (!userQuery) {
      return Response.json({ error: "Query is required" }, { status: 400 });
    }

    // 1. Generate embedding for the user's query
    const embeddingResult = await ai.models.embedContent({
      model: "gemini-embedding-001",
      contents: userQuery,
      config: {
        outputDimensionality: 1536,
      },
    });

    const queryEmbedding =
      embeddingResult.embeddings?.[0]?.values ||
      embeddingResult.embeddings?.values;

    if (!queryEmbedding || !Array.isArray(queryEmbedding)) {
      throw new Error("Failed to generate query embedding");
    }

    // 2. Search for similar documents in Supabase
    const { data: matches, error: searchError } = await supabase.rpc(
      "match_documents",
      {
        query_embedding: queryEmbedding,
        match_count: 5,
      },
    );

    if (searchError) {
      console.error("Search error:", searchError);
      throw new Error("Failed to search documents");
    }

    // 3. Build context from retrieved documents
    const typedMatches = matches as DocumentMatch[] | null;
    const context =
      typedMatches && typedMatches.length > 0
        ? typedMatches.map((match) => match.content).join("\n\n")
        : "No relevant documents found.";

    // 4. Generate response using retrieved context
    const systemPrompt = `You are a helpful assistant that answers questions based on the provided context, and connects with the user emotionally, tries to understand them, what would be bothering them, and then give a compassionate helping response.. 
Use only the information from the context to answer the question. 
If the context doesn't contain enough information to answer the question, say so clearly and ask for more details to better understand what the user wants by connecting with the emotionally.

Context:
${context}

Question: ${userQuery}`;

    const { text } = await generateText({
      model: google("gemini-2.5-flash"),
      prompt: systemPrompt,
    });

    return new NextResponse(
      JSON.stringify({
        response: text,
        sources: typedMatches
          ? typedMatches.map((match) => match.metadata)
          : [],
        similarityScores: typedMatches
          ? typedMatches.map((match) => match.similarity)
          : [],
      }),
      {
        status: 200,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Content-Type": "application/json",
        },
      },
    );
  } catch (error) {
    console.error("Error in chat API:", error);
    return Response.json(
      { error: "Failed to generate response" },
      { status: 500 },
    );
  }
}
