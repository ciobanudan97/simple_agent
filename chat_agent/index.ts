import { ChatOpenAI } from "@langchain/openai";
import * as readline from "node:readline";

const model = new ChatOpenAI({
    modelName: "gpt-4o-mini",
    temperature: 0.1,
    apiKey: process.env.OPENAI_API_KEY,
});

const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    prompt: "Enter your question: "
});

async function main() {
    rl.prompt();

    rl.on("line", async (line) => {
        const question = line.trim();
        if (question.toLowerCase() === "exit") {
            rl.close();
            return;
        }
        try {
            const res = await model.invoke(question);
            console.log("Response:", res.content);
        } catch (error) {
            console.error("Error:", error);
        }
        rl.prompt();
    });

    rl.on("close", () => {
        console.log("Goodbye!");
        process.exit(0);
    });
}

main();
