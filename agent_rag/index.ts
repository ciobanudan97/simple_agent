import "cheerio";
import { createAgent, tool } from "langchain";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import * as z from "zod";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { OpenAIEmbeddings } from "@langchain/openai";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";


const loader = new PDFLoader("./nke-10k-2023.pdf");

const docs = await loader.load();

const embeddings = new OpenAIEmbeddings({
    model: "text-embedding-3-large",
    apiKey: process.env.OPENAI_API_KEY
});

const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200
});

const allSplits = await splitter.splitDocuments(docs);

const vectorStore = new MemoryVectorStore(embeddings);


await vectorStore.addDocuments(allSplits)

const retrieveSchema = z.object({ query: z.string() });

const retrieve = tool(
    async ({ query }) => {
        const retrievedDocs = await vectorStore.similaritySearch(query, 2);
        const serialized = retrievedDocs
            .map(
                (doc) => `Source: ${doc.metadata.source}\nContent: ${doc.pageContent}`
            )
            .join("\n");
        return [serialized, retrievedDocs];
    },
    {
        name: "retrieve",
        description: "Retrieve information related to a query.",
        schema: retrieveSchema,
        responseFormat: "content_and_artifact",
    }
);

const agent = createAgent({ model: "gpt-5", tools: [retrieve] });

let inputMessage = "What was Nike's revenue in 2023?";

let agentInputs = { messages: [{ role: "user", content: inputMessage }] };


const stream = await agent.stream(agentInputs, {
    streamMode: "values",
});

for await (const step of stream) {
    const lastMessage = step.messages[step.messages.length - 1];
    console.log(`[${lastMessage.role}]: ${lastMessage.content}`);
    console.log("-----\n");
}