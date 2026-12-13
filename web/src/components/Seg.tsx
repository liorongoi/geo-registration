/** A row of radio buttons drawn as one segmented control. */
export function Seg<T extends string | number>(props: {
  name: string;
  label: string;
  options: readonly T[];
  value: T;
  text: (v: T) => string;
  onChange: (v: T) => void;
}) {
  return (
    <div className="field inline">
      <span id={`${props.name}-label`}>{props.label}</span>
      <div className="seg" role="radiogroup" aria-labelledby={`${props.name}-label`}>
        {props.options.map((v) => (
          <label key={v}>
            <input
              type="radio"
              name={props.name}
              id={`${props.name}-${v}`}
              checked={props.value === v}
              onChange={() => props.onChange(v)}
            />
            <span>{props.text(v)}</span>
          </label>
        ))}
      </div>
    </div>
  );
}
