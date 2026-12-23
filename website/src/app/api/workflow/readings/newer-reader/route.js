import { forwardReading } from "../_forward.js";

export async function POST(request) {
  return forwardReading(request, "/workflow/readings/newer-reader", {
    failed: "The recording is not being read again, because something went wrong in the app. Try again.",
    unsure: "The app did not answer in time. Look at your batches on the home page before you try again.",
  });
}
