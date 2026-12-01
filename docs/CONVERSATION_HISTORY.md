# Conversation history

## Short answer

You can give the model several earlier messages as part of one prompt. The program does not remember or add those messages for you. Each generation request starts fresh.

| Question | What happens now |
|---|---|
| Can I include earlier turns? | Yes. Put the earlier messages and the new question together in the prompt. Use the role markers expected by the model. |
| Does the KV cache stay between requests? | No. It is created for one request and removed when that request ends. It is reused while generating that request's tokens. |
| Does an open session remember my messages? | No. It keeps the model, tokenizer, and compute settings loaded, but it does not keep the conversation text. |
| Does interactive mode remember earlier lines? | No. Each line is a new request, even though the model stays loaded. |
| Are conversations saved when the program closes? | No. The program does not save chat history. Files under `.models/` are converted model files, not conversation logs. |
| What happens when the context limit is reached? | The program drops the oldest tokens to make room. With a KV cache, it rebuilds the cache from the remaining text. |

## How it works

The command-line program opens one engine and keeps it loaded while you use interactive mode. For each line, it makes a new prompt and sends it to the runtime. It does not add previous questions or answers.

For every request, the runtime converts the supplied text to token IDs and creates temporary generation state. This includes the prompt, output tokens, and, when supported, a KV cache. The cache speeds up token generation within that request. The runtime frees it when generation finishes, so a later request cannot reuse it.

When the context limit is full, the runtime removes the oldest tokens. For adapters with a KV cache, it resets and rebuilds the cache to match the shortened context. Other adapters run the shortened context again.

The model and tokenizer can stay loaded between requests. That saves reload time, but it is not chat memory. Closing the engine removes those loaded resources. No conversation text is written to disk.

## Include earlier messages yourself

To include conversation history, send the full conversation again with the new question. Use the message format expected by the model. This example shows the idea only; the labels may not match your model:

```sh
./llm_loader --model ./chat-model.bin --prompt \
  'User: Hi. Assistant: Hello. User: What did I ask first? Assistant:' \
  --max-new-tokens 40
```

The current interactive command accepts one line at a time and does not build this history automatically. A client using the runtime API can keep a transcript and send the full prompt for each request.

## Tests

`tests/reference_public_decoder.py` checks that two requests do not accidentally share a KV cache. `tests/test_runtime.c` checks what happens when the context limit is reached. These tests do not add chat history or save conversations.

## Not implemented

The program does not automatically format chats, collect earlier turns, save or reload conversations, or provide a server API for named conversations. A separate client can manage the conversation and pass its text to the inference engine.
