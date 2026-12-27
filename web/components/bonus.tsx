"use client";

import { useState } from "react";
import { Example, Failure, Lead, Note, Range, Table, TextForm } from "@/components/ui";
import { Method } from "@/components/method";
import { useCall } from "@/lib/api";

export function Summary() {
  const [text, setText] = useState("");
  const [count, setCount] = useState(3);
  const { data, error, busy, run } = useCall<{ total: number; sentences: { index: number; text: string }[] }>();
  return (
    <>
      <Lead>Le résumé garde les phrases du texte dont les mots ont le plus fort TF-IDF. Aucune phrase n’est inventée.</Lead>
      <Method id="summary" />
      <TextForm value={text} onChange={setText} busy={busy} action="Résumer" max={20000} rows={8} label="Texte de plusieurs paragraphes" onRun={() => run("summary", { text, count })}>
        <Range label="Nombre de phrases" value={count} min={1} max={10} onChange={setCount} />
      </TextForm>
      <Failure text={error} />
      {data && (data.sentences.length ? (
        <><p>{data.sentences.length} phrases gardées sur {data.total}.</p>
          <ol className="steps">{data.sentences.map((s) => <li key={s.index}><b>Phrase {s.index + 1}</b><p dir="auto">{s.text}</p></li>)}</ol></>
      ) : <Note>Texte trop court pour un résumé.</Note>)}
    </>
  );
}

export function Spam() {
  const [text, setText] = useState("Congratulations! You have won a free prize. Call now to claim your £1000 reward.");
  const { data, error, busy, run } = useCall<{ model: string; spam: boolean; reasons: { term: string; weight: number }[] }>();
  return (
    <>
      <Lead>Un classifieur sur TF-IDF, choisi par validation croisée (K-Fold, k = 5) sur des SMS en anglais.</Lead>
      <Method id="spam" />
      <TextForm value={text} onChange={setText} busy={busy} action="Vérifier le message" label="SMS en anglais" rows={3} onRun={() => run("spam", { text, lang: "en" })} />
      <p className="examples"><Example text="Hey, are we still meeting for lunch tomorrow?" busy={busy} onPick={(t) => { setText(t); run("spam", { text: t }); }}>Message normal</Example></p>
      <Failure text={error} />
      {data && (
        <>
          <p className="answer">{data.spam ? "Spam" : "Message normal"} <small>{data.model}</small></p>
          <Table head={["Terme", "Poids", "Pousse vers"]} rows={data.reasons.map((r) => [r.term, r.weight.toLocaleString("fr-FR", { minimumFractionDigits: 3 }), r.weight > 0 ? "spam" : "message normal"])} />
        </>
      )}
    </>
  );
}
