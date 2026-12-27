import { Generation, Ner, Sentiment, Translation } from "@/components/chapter4";
import { Chapter } from "@/components/ui";

export default function Page() {
  return (
    <Chapter title="NLP avec Deep Learning" intro="Chapitre 4. Des réseaux entraînés pour ce projet, avec les architectures du cours."
      notions={[
        { id: "sentiment", title: "Sentiment : CNN, RNN, LSTM, GRU", view: <Sentiment /> },
        { id: "ner", title: "Entités : Bi-LSTM-CRF", view: <Ner /> },
        { id: "gen", title: "Génération de texte", view: <Generation /> },
        { id: "seq", title: "Traduction : Seq2Seq", view: <Translation /> },
      ]} />
  );
}
