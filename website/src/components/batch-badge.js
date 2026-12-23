import { batchStateText, batchTone } from "@/lib/batch-state";

export function BatchBadge({ status, recordings }) {
  return <span className="status-badge batch-badge" data-status={batchTone(status, recordings)}>{batchStateText(status, recordings)}</span>;
}
