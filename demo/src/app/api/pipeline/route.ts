import { runPipeline } from '@/lib/algorithm';
import type { UserAction } from '@/lib/algorithm';

export async function POST(request: Request): Promise<Response> {
  try {
    const body = await request.json();
    const {
      history,
      topKRetrieval = 20,
      topKDisplay = 10,
    }: { history: UserAction[]; topKRetrieval: number; topKDisplay: number } = body;

    if (!Array.isArray(history)) {
      return new Response(JSON.stringify({ error: 'history must be an array' }), {
        status: 400,
        headers: { 'Content-Type': 'application/json' },
      });
    }

    const result = runPipeline(history, topKRetrieval, topKDisplay);

    return new Response(JSON.stringify(result), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  } catch (err) {
    return new Response(JSON.stringify({ error: 'Internal server error', detail: String(err) }), {
      status: 500,
      headers: { 'Content-Type': 'application/json' },
    });
  }
}
